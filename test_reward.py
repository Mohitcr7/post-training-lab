from decimal import Decimal

import pytest

from reward import correctness_reward, lenient_answer, strict_answer


def score(text, answer="42"):
    return correctness_reward([[{"role": "assistant", "content": text}]], [answer])[0]


@pytest.mark.parametrize("text, answer", [
    (r"6 * 7 = \boxed{42}", "42"),
    (r"\[ \boxed{42} \]", "42"),
    (r"The cost is \(\boxed{42}\) dollars.", "42"),
    (r"\(\boxed{42}\) machines make 50 phones a minute.", "42"),  # other numbers after the box
    (r"\boxed{ 42 }", "42"),
    (r"\boxed{$42}", "42"),
    (r"\boxed{\$42}", "42"),
    (r"\boxed{42.00}", "42"),
    (r"\boxed{1,234}", "1234"),
    (r"\boxed{1234}", "1,234"),
    (r"\boxed{-5}", "-5"),
    (r"\boxed{0.5}", "0.5"),
])
def test_right_answers_score_one(text, answer):
    assert score(text, answer) == 1.0
    assert lenient_answer(text) == strict_answer(text)


@pytest.mark.parametrize("text", [
    r"6 * 7 = 42, so \boxed{43}",        # right working, wrong final answer
    r"\boxed{420}",                      # right digits as a prefix
    r"\boxed{142}",                      # right digits as a suffix
    r"\boxed{-42}",                      # wrong sign
    r"\boxed{42.5}",
    r"\boxed{4,2}",                      # malformed thousands separator
    r"\boxed{41} or \boxed{42}",         # two boxes, last one right
    r"\boxed{42} or \boxed{43}",         # two boxes, first one right
    r"\boxed{42} \boxed{42}",            # box repeated
    r"\boxed{42} \boxed{}",
    r"\boxed{42 or 43}",                 # hedge
    r"\boxed{41, 42}",                   # number list
    r"\boxed{x = 42}",
    r"\boxed{6 \times 7}",               # right value, not worked out
    r"\boxed{\frac{84}{2}}",
    r"\boxed{\boxed{42}}",               # nested boxes
    r"\boxed{{42}}",                     # nested braces
    r"\boxed{42 \text{ apples}}",        # unit inside the box
    r"\boxed{42",                        # cut off before the brace closes
    r"\boxed{}",
    r"\boxed{<number>}",
    r"\boxed{forty-two}",
    "\\boxed{\uff14\uff12}",             # full-width digits
    r"\fbox{42}",
    "The answer is 42",                  # right number, wrong format
    "#### 42",
    "",
])
def test_wrong_or_gamed_answers_score_zero(text):
    assert score(text) == 0.0


def test_batch_keeps_order_and_accepts_plain_strings():
    assert correctness_reward([r"\boxed{1}", r"\boxed{1}", r"\boxed{2}"], ["1", "2", "2"]) == [1.0, 0.0, 1.0]


def test_mismatched_batch_raises():
    with pytest.raises(ValueError):
        correctness_reward([r"\boxed{1}"], ["1", "2"])


@pytest.mark.parametrize("text, number", [
    ("so 40 + 2 = 42 apples.", 42),
    ("costs $1,200.", 1200),
    (r"\boxed{42 \text{ apples}} for 7 people", 42),
    (r"\boxed{41} no, \boxed{42}", 42),
    (r"it is 42, \boxed{}", 42),
])
def test_lenient_finds_answers_that_break_the_format(text, number):
    assert strict_answer(text) is None
    assert lenient_answer(text) == Decimal(number)


def test_lenient_without_digits_is_none():
    assert lenient_answer("no digits") is None
