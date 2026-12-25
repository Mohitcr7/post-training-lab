"""Build the fixed GSM8K split and record the train/test overlap check in data/overlap.json."""
import hashlib
import json
import re
from pathlib import Path

from reward import strict_answer, to_number

DATASET, REVISION = "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"
DATA = Path(__file__).parent / "data"
VAL_SIZE = 300
NEAR_DUPLICATE = 0.6  # Jaccard overlap of word 5-grams

INSTRUCTION = r"Solve the problem step by step. Then give the final answer once, as a plain number inside \boxed{}."


def prompt(question):
    return [{"role": "user", "content": f"{question}\n\n{INSTRUCTION}"}]


def target(row):
    """The answer SFT trains on: the worked solution, then the required format."""
    return f"{row['solution']}\n\\boxed{{{row['answer']}}}"


def words(text):
    return re.findall(r"[a-z]+|[0-9.]*[0-9]", text.lower())


def ngrams(tokens, n=5):
    return {tuple(tokens[i:i + n]) for i in range(max(1, len(tokens) - n + 1))}


def template(text):
    """The question with every number masked: same story, different numbers."""
    return " ".join("N" if w[0].isdigit() or w[0] == "." else w for w in words(text))


def overlap(kept, held_out):
    """Indices in `kept` that repeat a held-out question, by three tests of rising looseness."""
    exact = {" ".join(words(r["question"])) for r in held_out}
    masked = {template(r["question"]) for r in held_out}
    index = {}
    grams = [ngrams(words(r["question"])) for r in held_out]
    for j, g in enumerate(grams):
        for gram in g:
            index.setdefault(gram, []).append(j)
    hits = {"exact": [], "same_template": [], "near_duplicate": []}
    for i, row in enumerate(kept):
        if " ".join(words(row["question"])) in exact:
            hits["exact"].append(i)
        if template(row["question"]) in masked:
            hits["same_template"].append(i)
        mine, shared = ngrams(words(row["question"])), {}
        for gram in mine:
            for j in index.get(gram, ()):
                shared[j] = shared.get(j, 0) + 1
        if any(c / (len(mine) + len(grams[j]) - c) >= NEAR_DUPLICATE for j, c in shared.items()):
            hits["near_duplicate"].append(i)
    return hits


def convert(row):
    solution, answer = row["answer"].split("####")
    solution = re.sub(r"<<.*?>>", "", solution).strip()  # drop GSM8K calculator annotations
    return {"question": row["question"].strip(), "solution": solution, "answer": f"{to_number(answer.strip()):f}"}


def load(split):
    return [json.loads(line) for line in (DATA / f"{split}.jsonl").open()]


def main():
    from datasets import load_dataset
    raw = load_dataset(DATASET, "main", revision=REVISION)
    test = [convert(r) for r in raw["test"]]
    pool = [convert(r) for r in raw["train"]]
    # Order by hash of the text, so the split never depends on a random generator.
    pool.sort(key=lambda r: hashlib.sha256(r["question"].encode()).hexdigest())
    val, train = pool[:VAL_SIZE], pool[VAL_SIZE:]

    found = {"train_vs_test": overlap(train, test), "val_vs_test": overlap(val, test),
             "train_vs_val": overlap(train, val)}
    drop = {i for name in ("train_vs_test", "train_vs_val") for ids in found[name].values() for i in ids}
    removed = [train[i]["question"] for i in sorted(drop)]
    train = [r for i, r in enumerate(train) if i not in drop]
    after = {"train_vs_test": overlap(train, test), "train_vs_val": overlap(train, val)}

    for r in train + val + test:
        assert strict_answer(target(r)) == to_number(r["answer"]), r

    DATA.mkdir(exist_ok=True)
    splits = {"train": train, "val": val, "test": test}
    for name, rows in splits.items():
        (DATA / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    count = lambda checks: {k: {t: len(ids) for t, ids in v.items()} for k, v in checks.items()}
    report = {
        "dataset": DATASET, "revision": REVISION, "near_duplicate_threshold": NEAR_DUPLICATE,
        "sizes": {name: len(rows) for name, rows in splits.items()},
        "sha256": {name: hashlib.sha256((DATA / f"{name}.jsonl").read_bytes()).hexdigest() for name in splits},
        "overlap_before_removal": count(found), "overlap_after_removal": count(after),
        "removed_from_train": removed,
    }
    (DATA / "overlap.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "removed_from_train"}, indent=2))
    assert not any(ids for v in after.values() for ids in v.values()), "train still overlaps held-out data"


if __name__ == "__main__":
    main()
