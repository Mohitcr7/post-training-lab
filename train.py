"""Train one LoRA stage: `sft` on worked solutions, or `grpo` on the code-checked reward."""
import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig

import data
import model as models
from reward import correctness_reward


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["sft", "grpo"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", nargs="*", default=[], help="adapters merged into the base model first")
    p.add_argument("--lr", type=float)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--max-completion-length", type=int, default=400, help="same limit as evaluate.py")
    p.add_argument("--steps-per-generation", type=int, default=4,
                   help="sample this many batches at once: on a T4 a big batch costs little more than a small one")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    model, tok = models.load(a.start)
    rows = data.load("train")
    lora = LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM", target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    bf16 = models.dtype() == torch.bfloat16
    shared = dict(output_dir=str(a.out / "trainer"), seed=a.seed, bf16=bf16, fp16=not bf16,
                  logging_steps=1, save_strategy="no", report_to="none")

    if a.stage == "sft":
        from trl import SFTConfig, SFTTrainer
        train = Dataset.from_list([{
            "prompt": data.prompt(r["question"]),
            "completion": [{"role": "assistant", "content": f"{r['solution']}\n#### {r['answer']}"}],
        } for r in rows])
        config = SFTConfig(**shared, learning_rate=a.lr or 1e-4, num_train_epochs=1, max_steps=a.max_steps or -1,
                           per_device_train_batch_size=a.batch_size or 16, max_length=768)
        trainer = SFTTrainer(model=model, args=config, train_dataset=train, processing_class=tok, peft_config=lora)
    else:
        from trl import GRPOConfig, GRPOTrainer
        train = Dataset.from_list([{"prompt": data.prompt(r["question"]), "answer": r["answer"]} for r in rows])
        samples = (a.out / "train_samples.jsonl").open("w")

        def correctness(completions, answer, trainer_state, **kwargs):
            rewards = correctness_reward(completions, answer)
            for c, gold, r in zip(completions, answer, rewards):  # kept to read by hand for reward hacking
                samples.write(json.dumps({"step": trainer_state.global_step, "answer": gold, "reward": r,
                                          "completion": c[-1]["content"]}) + "\n")
            samples.flush()
            return rewards

        config = GRPOConfig(**shared, learning_rate=a.lr or 2e-5, max_steps=a.max_steps or 100,
                            per_device_train_batch_size=a.batch_size or 32, num_generations=a.num_generations,
                            max_completion_length=a.max_completion_length,
                            steps_per_generation=a.steps_per_generation)
        trainer = GRPOTrainer(model=model, args=config, train_dataset=train, processing_class=tok,
                              reward_funcs=correctness, peft_config=lora)

    start = time.time()
    trainer.train()
    trainer.save_model(str(a.out / "adapter"))
    log = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
           "learning_rate": config.learning_rate, "batch_size": config.per_device_train_batch_size,
           "device": models.device(), "seconds": round(time.time() - start, 1), "history": trainer.state.log_history}
    (a.out / "train.json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
