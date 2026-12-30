"""Offline unit tests for deterministic financial QA metrics."""

from __future__ import annotations

from ft_dpo.formatting import REFUSAL_TEXT
from ft_dpo.metrics import (
    extract_numbers,
    is_refusal,
    numeric_exact_match,
    rouge_l_score,
    score_predictions,
    token_f1,
)


def test_extract_numbers_normalizes_financial_units() -> None:
    assert "$1400000000" in extract_numbers("Revenue reached $1.4B")
    assert "$1400000000" in extract_numbers("Revenue reached $1.4 billion")
    assert "14.2%" in extract_numbers("Margin improved by 14.2% YoY")
    assert "FY2023" in extract_numbers("During FY2023 results were strong")


def test_numeric_exact_match() -> None:
    ref = "Total revenue was $1.4B in FY2023, up 14.2%."
    assert numeric_exact_match("Acme posted $1.4 billion in FY2023 (+14.2%).", ref) == 1.0
    assert numeric_exact_match("Acme posted $1.9 billion in FY2023 (+14.2%).", ref) == 0.0
    assert numeric_exact_match("No figures here.", "Qualitative statement only.") is None


def test_token_f1_and_rouge_l() -> None:
    ref = "Operating income increased to $320 million in FY2023."
    assert token_f1(ref, ref) == 1.0
    assert rouge_l_score(ref, ref) == 1.0
    assert token_f1("unrelated words", ref) == 0.0
    assert rouge_l_score("unrelated words", ref) == 0.0
    partial = "Operating income was $320 million."
    assert 0.0 < token_f1(partial, ref) < 1.0
    assert 0.0 < rouge_l_score(partial, ref) < 1.0


def test_is_refusal_detection() -> None:
    assert is_refusal(REFUSAL_TEXT) is True
    assert is_refusal("This cannot be determined from the provided 10-K excerpt.") is True
    assert is_refusal("Revenue grew 14% to $1.4 billion.") is False


def test_score_predictions_aggregates_all_metrics() -> None:
    records = [
        {
            "prediction": "Total revenue was $1.4B in FY2023.",
            "reference": "Total revenue was $1.4 billion in FY2023.",
            "is_mismatch": False,
        },
        {
            "prediction": REFUSAL_TEXT,
            "reference": REFUSAL_TEXT,
            "is_mismatch": True,
        },
        {
            "prediction": "They earned $500 million.",
            "reference": REFUSAL_TEXT,
            "is_mismatch": True,
        },
    ]
    scores = score_predictions(records)
    assert scores["numeric_exact_match"] == 1.0
    assert scores["mismatch_refusal_acc"] == 0.5
    assert scores["n_in_context"] == 1
    assert scores["n_numeric"] == 1
    assert scores["n_mismatch"] == 2
