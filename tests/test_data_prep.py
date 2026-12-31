"""Offline unit tests for deterministic splitting, DPO pair schema, and perturbation."""

from __future__ import annotations

import random

from ft_dpo.data_prep import (
    build_dpo_pairs,
    build_eval_set,
    build_sft_records,
    perturb_answer,
    split_by_ticker,
    verify_zero_leakage,
)
from ft_dpo.formatting import REFUSAL_TEXT

SAMPLE_ROWS = [
    {
        "ticker": "AAPL",
        "filing": "10-K-2023",
        "context": "Apple generated $383.3 billion in total net sales in FY2023.",
        "question": "What were Apple's total net sales in FY2023?",
        "answer": "Apple's total net sales were $383.3 billion in FY2023.",
    },
    {
        "ticker": "AAPL",
        "filing": "10-K-2023",
        "context": "Services gross margin reached 70.8% during fiscal 2023.",
        "question": "What was Apple's Services gross margin in fiscal 2023?",
        "answer": "Services gross margin was 70.8%.",
    },
    {
        "ticker": "MSFT",
        "filing": "10-K-2023",
        "context": "Microsoft reported $211.9 billion in revenue in FY2023.",
        "question": "What was Microsoft's revenue in FY2023?",
        "answer": "Microsoft reported $211.9 billion in revenue in FY2023.",
    },
    {
        "ticker": "MSFT",
        "filing": "10-K-2023",
        "context": "Intelligent Cloud revenue increased 17% year-over-year.",
        "question": "How much did Intelligent Cloud revenue grow?",
        "answer": "Intelligent Cloud revenue grew 17% year-over-year.",
    },
    {
        "ticker": "NVDA",
        "filing": "10-K-2023",
        "context": "NVIDIA Data Center revenue was $15.0 billion in fiscal 2023.",
        "question": "What was NVIDIA Data Center revenue in fiscal 2023?",
        "answer": "NVIDIA Data Center revenue was $15.0 billion.",
    },
    {
        "ticker": "AMZN",
        "filing": "10-K-2023",
        "context": "AWS operating income totaled $22.8 billion in FY2022.",
        "question": "What was AWS operating income in FY2022?",
        "answer": "AWS operating income was $22.8 billion.",
    },
    {
        "ticker": "GOOGL",
        "filing": "10-K-2023",
        "context": "Alphabet had $282.8 billion in consolidated revenues in 2022.",
        "question": "What were Alphabet's consolidated revenues in 2022?",
        "answer": "Alphabet's consolidated revenues were $282.8 billion.",
    },
]


def test_split_by_ticker_is_deterministic_and_leak_free() -> None:
    train1, val1, test1 = split_by_ticker(SAMPLE_ROWS, seed=42)
    train2, val2, test2 = split_by_ticker(SAMPLE_ROWS, seed=42)

    assert train1 == train2
    assert val1 == val2
    assert test1 == test2
    assert len(train1) > 0 and len(val1) > 0 and len(test1) > 0
    verify_zero_leakage(train1, val1, test1)


def test_build_sft_records_schema() -> None:
    records = build_sft_records(SAMPLE_ROWS[:3], max_samples=2, seed=42)
    assert len(records) == 2
    for rec in records:
        roles = [m["role"] for m in rec["messages"]]
        assert roles == ["system", "user", "assistant"]


def test_perturb_answer_modifies_numeric_and_text_answers() -> None:
    rng = random.Random(42)
    numeric = "Revenue was $1.4 billion, up 14.2%."
    perturbed_num = perturb_answer(numeric, rng)
    assert perturbed_num != numeric

    non_numeric = "The company expanded into European markets."
    perturbed_txt = perturb_answer(non_numeric, rng)
    assert perturbed_txt != non_numeric
    assert "not stated in the filing" in perturbed_txt


def test_build_dpo_pairs_has_balanced_grounding_refusal_and_anti_refusal() -> None:
    pairs = build_dpo_pairs(SAMPLE_ROWS, max_pairs=6, seed=42)
    assert len(pairs) == 6
    pair_types = {p["pair_type"] for p in pairs}
    assert pair_types == {"numeric_grounding", "mismatch_refusal", "anti_over_refusal"}

    for pair in pairs:
        assert {"prompt", "chosen", "rejected", "pair_type", "ticker"}.issubset(pair.keys())
        assert pair["chosen"] != pair["rejected"]
        if pair["pair_type"] == "mismatch_refusal":
            assert pair["chosen"] == REFUSAL_TEXT
        elif pair["pair_type"] == "anti_over_refusal":
            assert pair["rejected"] == REFUSAL_TEXT
            assert pair["chosen"] != REFUSAL_TEXT

    explicit = build_dpo_pairs(SAMPLE_ROWS, n_factual=3, n_refusal=2, n_anti_refusal=1, seed=42)
    assert len(explicit) == 6
    counts = {t: sum(1 for p in explicit if p["pair_type"] == t) for t in pair_types}
    assert counts == {"numeric_grounding": 3, "mismatch_refusal": 2, "anti_over_refusal": 1}


def test_build_eval_set_counts_and_flags() -> None:
    eval_set = build_eval_set(SAMPLE_ROWS, n_in_context=4, n_mismatch=3, seed=42)
    assert len(eval_set) == 7
    assert sum(1 for r in eval_set if not r["is_mismatch"]) == 4
    assert sum(1 for r in eval_set if r["is_mismatch"]) == 3
    assert all(r["reference"] == REFUSAL_TEXT for r in eval_set if r["is_mismatch"])
