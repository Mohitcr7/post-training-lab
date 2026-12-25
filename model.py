"""Load the base model, with any trained adapters merged in order."""
import torch

MODEL, REVISION = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def dtype():
    """bfloat16 where the chip really has it. A Colab T4 does not, and Qwen can overflow in float16."""
    if torch.cuda.is_available() and not torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.float32
    return torch.bfloat16


def load(adapters=()):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    for path in adapters:  # merge in float32, so rounding does not eat a small LoRA update
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    # Qwen ships repetition_penalty and sampling defaults that would silently change "greedy" results.
    model.generation_config = GenerationConfig(
        eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    return model, tokenizer
