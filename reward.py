"""Answer parsing and the GRPO reward. No model code here, so the tests run anywhere."""
import re
from decimal import Decimal

NUM = r"-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
FINAL_LINE = re.compile(rf"####[ \t]*\$?({NUM})\.?")
ANY_NUM = re.compile(rf"(?<![0-9.,]){NUM}")


def to_number(text):
    return Decimal(text.replace(",", ""))


def strict_answer(text):
    """The number on the last line, only if it reads '#### <number>' and '####' appears once."""
    text = text.strip()
    if text.count("####") != 1:
        return None  # several final answers is a guess, not an answer
    match = FINAL_LINE.fullmatch(text.splitlines()[-1].strip())
    return to_number(match[1]) if match else None


def lenient_answer(text):
    """The last number anywhere. Reported beside strict so format gains and maths gains stay apart."""
    found = ANY_NUM.findall(text)
    return to_number(found[-1]) if found else None


def correctness_reward(completions, answer, **kwargs):
    """TRL reward: 1.0 for the right number in the required format, else 0.0."""
    texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
    return [float(strict_answer(t) == to_number(a)) for t, a in zip(texts, answer, strict=True)]
