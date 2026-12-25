"""Greedy evaluation. Writes every completion and a summary, so each reported number can be traced."""
import argparse
import json
import time
from pathlib import Path

import torch

import data
import model as models
from reward import lenient_answer, strict_answer, to_number


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--adapters", nargs="*", default=[], help="merged in the order given")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--limit", type=int)
    a = p.parse_args()

    device = models.device()
    model, tok = models.load(a.adapters)
    model.to(device, torch.float16 if device != "cpu" else torch.float32).eval()
    rows = data.load(a.split)[:a.limit]
    rows.sort(key=lambda r: len(r["question"]))  # similar lengths together, less padding

    records, start = [], time.time()
    for i in range(0, len(rows), a.batch_size):
        batch = rows[i:i + a.batch_size]
        text = [tok.apply_chat_template(data.prompt(r["question"]), tokenize=False, add_generation_prompt=True)
                for r in batch]
        inputs = tok(text, return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=a.max_new_tokens)
        for row, ids in zip(batch, out[:, inputs["input_ids"].shape[1]:].tolist()):
            ended = tok.eos_token_id in ids
            ids = ids[:ids.index(tok.eos_token_id)] if ended else ids
            completion, gold = tok.decode(ids, skip_special_tokens=True), to_number(row["answer"])
            records.append({
                "question": row["question"], "answer": row["answer"], "completion": completion,
                "strict": strict_answer(completion) == gold, "lenient": lenient_answer(completion) == gold,
                "formatted": strict_answer(completion) is not None, "truncated": not ended, "tokens": len(ids)})
        print(f"{len(records)}/{len(rows)} {time.time() - start:.0f}s", flush=True)

    mean = lambda key: sum(r[key] for r in records) / len(records)
    summary = {"split": a.split, "n": len(records), "model": models.MODEL, "revision": models.REVISION,
               "adapters": a.adapters, "device": device, "max_new_tokens": a.max_new_tokens,
               "seconds": round(time.time() - start, 1),
               **{k: mean(k) for k in ("strict", "lenient", "formatted", "truncated", "tokens")}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.split}_samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (a.out / f"{a.split}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
