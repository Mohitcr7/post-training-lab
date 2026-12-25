"""Run SFT, GRPO and evaluation end to end on a tiny random model. Offline, no download."""
import json
import sys

import pytest

import data
import model as models

CHATML = ("{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}{% endfor %}"
          "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, decoders, models as tm, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(tm.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    raw.pre_tokenizer, raw.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>", pad_token="<|pad|>",
                                  additional_special_tokens=["<|im_start|>"], chat_template=CHATML)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, tie_word_embeddings=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id))
    model.save_pretrained(tmp_path / "model")
    tok.save_pretrained(tmp_path / "model")
    rows = [{"question": f"What is {i} plus 1?", "solution": f"{i}+1={i + 1}", "answer": str(i + 1)} for i in range(8)]
    for split in ("train", "test"):
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(models, "MODEL", str(tmp_path / "model"))
    monkeypatch.setattr(data, "DATA", tmp_path)
    return tmp_path


def run(module, *args):
    sys.argv = [module.__name__, *map(str, args)]
    module.main()


def test_sft_then_grpo_then_evaluate(tiny):
    import evaluate
    import train
    sft, grpo = tiny / "sft", tiny / "grpo"
    run(train, "sft", "--seed", 0, "--out", sft, "--max-steps", 2, "--batch-size", 2)
    run(train, "grpo", "--seed", 0, "--out", grpo, "--start", sft / "adapter", "--max-steps", 2, "--batch-size", 4,
        "--num-generations", 2, "--max-completion-length", 8, "--steps-per-generation", 2)
    run(evaluate, "--split", "test", "--out", grpo, "--adapters", sft / "adapter", grpo / "adapter",
        "--batch-size", 4, "--max-new-tokens", 8)
    assert any("loss" in h for h in json.loads((sft / "train.json").read_text())["history"])
    history = json.loads((grpo / "train.json").read_text())["history"]
    assert any("rewards/correctness/mean" in h for h in history)
    assert len((grpo / "train_samples.jsonl").read_text().splitlines()) == 8  # one generation of 2 batches of 4
    summary = json.loads((grpo / "test.json").read_text())
    assert summary["n"] == 8 and 0 <= summary["strict"] <= summary["lenient"] <= 1
