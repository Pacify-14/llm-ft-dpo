"""Pure-Python deterministic evaluation metrics for financial QA."""

from __future__ import annotations

import re
from collections import Counter

from ft_dpo.formatting import REFUSAL_TEXT

_MULTIPLIERS = {
    "thousand": 1e3,
    "k": 1e3,
    "million": 1e6,
    "mn": 1e6,
    "m": 1e6,
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "trillion": 1e12,
    "tn": 1e12,
    "t": 1e12,
}

# Matches FY2023, $1.4B, 14.2%, 1,234.5 million, standalone numbers
_FY_PATTERN = re.compile(r"\bFY\s*(\d{2,4})\b", re.IGNORECASE)
_NUM_PATTERN = re.compile(
    r"(?P<currency>\$)?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<suffix>%|thousand|million|billion|trillion|bn|mn|tn|[kmbt]\b)?",
    re.IGNORECASE,
)

_REFUSAL_MARKERS = (
    REFUSAL_TEXT.lower(),
    "does not contain sufficient information",
    "not contain sufficient information",
    "does not provide enough information",
    "not provide enough information",
    "cannot be determined from the provided",
    "cannot answer based on the provided",
    "not mentioned in the provided",
    "not present in the provided",
    "insufficient information in the provided",
    "excerpt does not contain",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?")


def _format_scaled(value: float) -> str:
    if value == int(value):
        return str(int(value))
    return f"{value:.4f}".rstrip("0").rstrip(".")


def extract_numbers(text: str) -> list[str]:
    """Extract normalized financial/numeric tokens (dollars, percentages, FY years, numbers)."""
    results: list[str] = []
    seen_spans: list[tuple[int, int]] = []

    for match in _FY_PATTERN.finditer(text):
        year = match.group(1)
        if len(year) == 2:
            year = f"20{year}"
        results.append(f"FY{year}")
        seen_spans.append(match.span())

    for match in _NUM_PATTERN.finditer(text):
        start, end = match.span()
        if any(s <= start and end <= e for s, e in seen_spans):
            continue
        raw_num = match.group("num").replace(",", "")
        try:
            val = float(raw_num)
        except ValueError:
            continue
        suffix = (match.group("suffix") or "").lower()
        currency = "$" if match.group("currency") else ""

        if suffix == "%":
            results.append(f"{_format_scaled(val)}%")
        elif suffix in _MULTIPLIERS:
            scaled = val * _MULTIPLIERS[suffix]
            results.append(f"{currency}{_format_scaled(scaled)}")
        else:
            # Plain 4-digit years like 2023 keep canonical form
            results.append(f"{currency}{_format_scaled(val)}")

    return results


def numeric_exact_match(prediction: str, reference: str) -> float | None:
    """Return 1.0 if all reference numbers appear in prediction, 0.0 if not, None if no numbers in reference."""
    ref_nums = extract_numbers(reference)
    if not ref_nums:
        return None
    pred_nums = set(extract_numbers(prediction))
    return 1.0 if all(n in pred_nums for n in ref_nums) else 0.0


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-tokens F1 between prediction and reference."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l_score(prediction: str, reference: str) -> float:
    """Compute deterministic ROUGE-L F1 score via LCS over lowercase word tokens."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    m, n = len(ref_tokens), len(pred_tokens)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        ref_tok = ref_tokens[i - 1]
        for j in range(1, n + 1):
            if ref_tok == pred_tokens[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr

    lcs = prev[n]
    if lcs == 0:
        return 0.0
    precision = lcs / n
    recall = lcs / m
    return 2 * precision * recall / (precision + recall)


def is_refusal(text: str) -> bool:
    """Detect whether the model refused to answer due to missing/mismatched context."""
    normalized = " ".join(text.lower().strip().split())
    return any(marker in normalized for marker in _REFUSAL_MARKERS)


def score_predictions(records: list[dict]) -> dict[str, float]:
    """Aggregate ROUGE-L, Token F1, Numeric Exact-Match, and Mismatch Refusal Accuracy.

    Each record requires keys: `prediction`, `reference`, `is_mismatch` (bool).
    """
    rouge_scores: list[float] = []
    f1_scores: list[float] = []
    num_scores: list[float] = []
    refusal_hits: list[float] = []

    for rec in records:
        pred = str(rec.get("prediction", ""))
        ref = str(rec.get("reference", ""))
        mismatch = bool(rec.get("is_mismatch", False))

        if mismatch:
            refusal_hits.append(1.0 if is_refusal(pred) else 0.0)
        else:
            rouge_scores.append(rouge_l_score(pred, ref))
            f1_scores.append(token_f1(pred, ref))
            nem = numeric_exact_match(pred, ref)
            if nem is not None:
                num_scores.append(nem)

    def _mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return {
        "rouge_l": _mean(rouge_scores),
        "token_f1": _mean(f1_scores),
        "numeric_exact_match": _mean(num_scores),
        "mismatch_refusal_acc": _mean(refusal_hits),
        "n_in_context": len(rouge_scores),
        "n_numeric": len(num_scores),
        "n_mismatch": len(refusal_hits),
    }
