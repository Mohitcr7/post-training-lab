"""Rebuild the README results table from runs/*/test.json. No number in the table is typed by hand."""
import json
import re
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).parent
ARMS = [("base", "Untouched model"), ("sft", "SFT"), ("grpo", "GRPO only"), ("sft_grpo", "SFT then GRPO")]
COLUMNS = [("strict", "Strict accuracy"), ("lenient", "Lenient accuracy"), ("formatted", "Followed format"),
           ("truncated", "Hit length limit")]


def table(runs):
    lines = ["| Arm | Seeds | " + " | ".join(title for _, title in COLUMNS) + " | Strict, each seed |",
             "|---" * (len(COLUMNS) + 3) + "|"]
    sizes = set()
    for arm, title in ARMS:
        found = [json.loads(f.read_text()) for f in sorted(runs.glob(f"{arm}/test.json" if arm == "base" else
                                                                     f"{arm}-s[0-9]*/test.json"))]
        if not found:
            continue
        sizes |= {r["n"] for r in found}
        cells = [f"{100 * mean(r[k] for r in found):.1f}" +
                 (f" ± {100 * stdev(r[k] for r in found):.1f}" if len(found) > 1 else "") for k, _ in COLUMNS]
        each = ", ".join(f"{100 * r['strict']:.1f}" for r in found)
        lines.append(f"| {title} | {len(found)} | " + " | ".join(cells) + f" | {each} |")
    assert len(sizes) <= 1, f"arms were tested on different numbers of questions: {sizes}"
    lines.append(f"\nPercent of {sizes.pop() if sizes else 0} test questions. Mean ± sample standard deviation over "
                 "training seeds. The untouched model has one row value because greedy decoding has no seed.")
    return "\n".join(lines)


if __name__ == "__main__":
    text = table(ROOT / "runs")
    readme = ROOT / "README.md"
    if readme.exists():
        readme.write_text(re.sub(r"(<!-- results -->\n).*?(\n<!-- /results -->)",
                                 lambda m: m[1] + text + m[2], readme.read_text(), flags=re.S))
    print(text)
