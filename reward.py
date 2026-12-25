"""Answer parsing and the GRPO reward. No model code here, so the tests run anywhere."""
import re
from decimal import Decimal

NUM = r"-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
NUMBER_BOX = re.compile(rf"\\boxed\{{\s*(?:\\?\$)?\s*({NUM})\s*\}}")
ANY_BOX = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
ANY_NUM = re.compile(rf"(?<![0-9.,]){NUM}")


def to_number(text):
    return Decimal(text.replace(",", ""))


def strict_answer(text):
    r"""The number in \boxed{}, only if there is one box and it holds a plain number. Text may follow the box."""
    if text.count(r"\boxed") != 1:
        return None  # several boxed answers is a guess, not an answer
    match = NUMBER_BOX.search(text)
    return to_number(match[1]) if match else None


def lenient_answer(text):
    """The last number in the last box, or the last number anywhere if no box holds one.

    Reported beside strict, so format gains and maths gains stay apart. Strictly right is always leniently right.
    """
    boxes = ANY_BOX.findall(text)
    found = (ANY_NUM.findall(boxes[-1]) if boxes else []) or ANY_NUM.findall(text)
    return to_number(found[-1]) if found else None


def correctness_reward(completions, answer, **kwargs):
    """TRL reward: 1.0 for the right number in the required format, else 0.0."""
    texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
    return [float(strict_answer(t) == to_number(a)) for t, a in zip(texts, answer, strict=True)]
