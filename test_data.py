from data import convert, overlap, target
from reward import correctness_reward

A = {"question": "Tom has 3 red apples and buys 4 more apples at the market. How many apples does he have?"}


def hits(question):
    return {k: len(v) for k, v in overlap([{"question": question}], [A]).items()}


def test_overlap_catches_exact_renumbered_and_reworded_copies():
    assert hits(A["question"].upper() + " ")["exact"] == 1
    assert hits(A["question"].replace("3", "12"))["same_template"] == 1
    assert hits(A["question"].replace("does he have?", "does he own?"))["near_duplicate"] == 1
    assert not any(hits("A train leaves at 5 pm and travels 60 miles. When does it arrive?").values())


def test_convert_strips_annotations_and_splits_answer():
    row = convert({"question": " q ", "answer": "3+4=<<3+4=7>>7 apples\n#### 1,007"})
    assert row == {"question": "q", "solution": "3+4=7 apples", "answer": "1007"}
    assert correctness_reward([target(row)], [row["answer"]]) == [1.0]  # SFT teaches what GRPO rewards
