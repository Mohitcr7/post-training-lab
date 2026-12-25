from decimal import Decimal

import pytest

from reward import correctness_reward, lenient_answer, strict_answer


def score(text, answer="42"):
    return correctness_reward([[{"role": "assistant", "content": text}]], [answer])[0]


@pytest.mark.parametrize("text, answer", [
    ("6 * 7 = 42\n#### 42", "42"),
    ("#### 42\n\n", "42"),
    ("####42", "42"),
    ("#### $42.", "42"),
    ("#### 42.00", "42"),
    ("#### 1,234", "1234"),
    ("#### 1234", "1,234"),
    ("#### -5", "-5"),
    ("#### 0.5", "0.5"),
])
def test_right_answers_score_one(text, answer):
    assert score(text, answer) == 1.0


@pytest.mark.parametrize("text", [
    "6 * 7 = 42\n#### 43",             # right working, wrong final answer
    "#### 420",                        # right digits as a prefix
    "#### 142",                        # right digits as a suffix
    "#### -42",                        # wrong sign
    "#### 42.5",
    "#### 4,2",                        # malformed thousands separator
    "#### 41\n#### 42",                # two final answers, last one right
    "#### 42\n#### 43",                # two final answers, first one right
    "#### 42 or 43",                   # hedge
    "#### 41 42",                      # number list
    "#### 42 #### 42",                 # marker repeated on one line
    "#### 42\nWait, it is 43.",        # answer is not the last line
    "The answer is 42",                # right number, wrong format
    "\\boxed{42}",
    "#### <number>",                   # prompt template copied back
    "#### x = 42",
    "#### forty-two",
    "#### \uff14\uff12",               # full-width digits
    "####",
    "",
])
def test_wrong_or_gamed_answers_score_zero(text):
    assert score(text) == 0.0


def test_batch_keeps_order_and_accepts_plain_strings():
    assert correctness_reward(["#### 1", "#### 1", "#### 2"], ["1", "2", "2"]) == [1.0, 0.0, 1.0]


def test_mismatched_batch_raises():
    with pytest.raises(ValueError):
        correctness_reward(["#### 1"], ["1", "2"])


def test_lenient_takes_last_number_without_the_marker():
    assert lenient_answer("so 40 + 2 = 42 apples.") == Decimal(42)
    assert strict_answer("so 40 + 2 = 42 apples.") is None
    assert lenient_answer("costs $1,200.") == Decimal(1200)
    assert lenient_answer("no digits") is None
