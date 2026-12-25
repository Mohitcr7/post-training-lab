import json

from report import table


def test_table_averages_seeds_and_keeps_arms_apart(tmp_path):
    row = {"n": 10, "lenient": 0.5, "formatted": 1.0, "truncated": 0.0}
    for name, strict in [("base", 0.2), ("sft-s0", 0.3), ("sft-s1", 0.4), ("sft-s2", 0.5), ("sft_grpo-s0", 0.9)]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "test.json").write_text(json.dumps({**row, "strict": strict}))
    lines = table(tmp_path).splitlines()
    assert "| Untouched model | 1 | 20.0 |" in lines[2]
    assert "| SFT | 3 | 40.0 ± 10.0 |" in lines[3] and lines[3].endswith("| 30.0, 40.0, 50.0 |")
    assert "| SFT then GRPO | 1 | 90.0 |" in lines[4]
