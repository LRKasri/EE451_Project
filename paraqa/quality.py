"""SQuAD v1.1 answer normalisation, exact match and token F1 (official evaluation rules)."""
from __future__ import annotations

import re
import string
from collections import Counter


def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact(prediction: str, truth: str) -> float:
    return float(normalize(prediction) == normalize(truth))


def f1(prediction: str, truth: str) -> float:
    p, t = normalize(prediction).split(), normalize(truth).split()
    common = Counter(p) & Counter(t)
    same = sum(common.values())
    if not p or not t:
        return float(p == t)
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(t)
    return 2 * precision * recall / (precision + recall)


def score(prediction: str, truths: list[str]) -> dict[str, float]:
    """Best score over reference answers, on the 0-100 scale."""
    return {"em": 100.0 * max(exact(prediction, t) for t in truths),
            "f1": 100.0 * max(f1(prediction, t) for t in truths)}


def contained(prediction: str, truths: list[str]) -> float:
    """100 if some normalised reference answer appears as a whole-word span of the normalised
    prediction, else 0. Unlike EM/F1 this does not punish wording around the answer."""
    padded = " " + normalize(prediction) + " "
    return 100.0 * float(any((" " + normalize(t) + " ") in padded for t in truths if normalize(t)))
