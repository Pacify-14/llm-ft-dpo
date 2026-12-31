"""Zero-leakage data preparation for SEC 10-K SFT, DPO, and evaluation."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console

from ft_dpo.formatting import REFUSAL_TEXT, build_messages, build_user_prompt

app = typer.Typer(add_completion=False, help="Prepare SEC 10-K SFT, DPO, and eval splits.")
console = Console()

_NUMBER_TO_PERTURB = re.compile(r"\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?|\$?\d+(?:\.\d+)?%?")
_HALLUCINATION_SUFFIX = (
    " Additionally, management projected an unconfirmed 25% expansion next quarter based on "
    "analyst speculation not stated in the filing."
)


def _normalize_row(row: dict[str, Any]) -> dict[str, str]:
    return {
        "question": str(row["question"]).strip(),
        "answer": str(row["answer"]).strip(),
        "context": str(row["context"]).strip(),
        "ticker": str(row.get("ticker", "UNKNOWN")).strip().upper(),
        "filing": str(row.get("filing", "")).strip(),
    }


def split_by_ticker(
    rows: list[dict[str, Any]],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Split rows deterministically grouped by ticker so test evaluates unseen filings."""
    normalized = [_normalize_row(r) for r in rows if r.get("question") and r.get("answer") and r.get("context")]
    by_ticker: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in normalized:
        by_ticker[row["ticker"]].append(row)

    tickers = sorted(by_ticker.keys())
    rng = random.Random(seed)
    rng.shuffle(tickers)

    if len(tickers) < 3:
        raise ValueError(f"Need at least 3 distinct tickers for train/val/test split, got {len(tickers)}")

    n_train = max(1, int(round(len(tickers) * train_ratio)))
    n_val = max(1, int(round(len(tickers) * val_ratio)))
    if n_train + n_val >= len(tickers):
        n_train = max(1, len(tickers) - 2)
        n_val = 1

    train_tickers = set(tickers[:n_train])
    val_tickers = set(tickers[n_train : n_train + n_val])
    test_tickers = set(tickers[n_train + n_val :])

    train = [r for t in sorted(train_tickers) for r in by_ticker[t]]
    val = [r for t in sorted(val_tickers) for r in by_ticker[t]]
    test = [r for t in sorted(test_tickers) for r in by_ticker[t]]

    # Remove any accidental duplicate question/context across splits
    seen_train_q = {r["question"].lower() for r in train}
    seen_train_c = {r["context"].lower() for r in train}
    val = [r for r in val if r["question"].lower() not in seen_train_q and r["context"].lower() not in seen_train_c]
    seen_tv_q = seen_train_q | {r["question"].lower() for r in val}
    seen_tv_c = seen_train_c | {r["context"].lower() for r in val}
    test = [r for r in test if r["question"].lower() not in seen_tv_q and r["context"].lower() not in seen_tv_c]

    verify_zero_leakage(train, val, test)
    return train, val, test


def verify_zero_leakage(
    train: list[dict[str, str]],
    val: list[dict[str, str]],
    test: list[dict[str, str]],
) -> None:
    """Raise ValueError if any ticker, question, or context overlaps between splits."""
    pairs = [("train", train, "val", val), ("train", train, "test", test), ("val", val, "test", test)]
    for name_a, split_a, name_b, split_b in pairs:
        for field in ("ticker", "question", "context"):
            set_a = {r[field].lower() for r in split_a}
            set_b = {r[field].lower() for r in split_b}
            overlap = set_a & set_b
            if overlap:
                raise ValueError(f"Data leakage detected between {name_a} and {name_b} on '{field}': {len(overlap)} overlaps")


def perturb_answer(answer: str, rng: random.Random) -> str:
    """Deterministically perturb numeric figures by ±15-40% or append unsupported speculation."""
    def _shift_match(match: re.Match[str]) -> str:
        token = match.group(0)
        prefix = "$" if token.startswith("$") else ""
        suffix = "%" if token.endswith("%") else ""
        raw = token.strip("$%").replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            return token
        # Avoid turning 4-digit years into nonsensical strings; shift magnitude figures
        if 1990 <= value <= 2035 and "." not in raw and not prefix and not suffix:
            return str(int(value) - 1)
        if value == 0:
            return token
        factor = rng.uniform(1.15, 1.40) if rng.random() < 0.5 else rng.uniform(0.60, 0.85)
        new_val = value * factor
        if "." in raw:
            decimals = len(raw.split(".")[1])
            formatted = f"{new_val:,.{decimals}f}"
        else:
            formatted = f"{int(round(new_val)):,}"
        return f"{prefix}{formatted}{suffix}"

    perturbed, count = _NUMBER_TO_PERTURB.subn(_shift_match, answer)
    if count > 0 and perturbed != answer:
        return perturbed
    return f"{answer.rstrip('. ')}.{_HALLUCINATION_SUFFIX}"


def build_sft_records(
    rows: list[dict[str, str]],
    max_samples: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build chat-formatted SFT records."""
    rng = random.Random(seed)
    pool = list(rows)
    rng.shuffle(pool)
    if max_samples is not None:
        pool = pool[:max_samples]
    return [
        {
            "messages": build_messages(r["context"], r["question"], r["answer"]),
            "ticker": r["ticker"],
            "filing": r["filing"],
        }
        for r in pool
    ]


def _pick_mismatch_context(
    row: dict[str, str],
    rows_by_ticker: dict[str, list[dict[str, str]]],
    other_tickers_map: dict[str, list[str]],
    rng: random.Random,
) -> dict[str, str] | None:
    candidates = other_tickers_map.get(row["ticker"], [])
    if not candidates:
        return None
    other_ticker = rng.choice(candidates)
    return rng.choice(rows_by_ticker[other_ticker])


def build_dpo_pairs(
    rows: list[dict[str, str]],
    max_pairs: int | None = None,
    seed: int = 42,
    n_factual: int | None = None,
    n_refusal: int | None = None,
    n_anti_refusal: int | None = None,
) -> list[dict[str, str]]:
    """Build balanced DPO preference pairs with anti-over-refusal regularization.

    Default calibrated split ratio (300 : 250 : 100 = 650 train pairs):
    - ``numeric_grounding``: valid in-context answer (chosen) vs. perturbed answer (rejected)
    - ``mismatch_refusal``: REFUSAL_TEXT (chosen) vs. ungrounded answer on mismatched filing (rejected)
    - ``anti_over_refusal``: valid in-context answer (chosen) vs. REFUSAL_TEXT (rejected)
    """
    rng = random.Random(seed)
    pool = list(rows)
    rng.shuffle(pool)

    rows_by_ticker: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        rows_by_ticker[r["ticker"]].append(r)
    all_tickers = sorted(rows_by_ticker.keys())
    other_tickers_map = {t: [o for o in all_tickers if o != t] for t in all_tickers}

    if n_factual is None or n_refusal is None or n_anti_refusal is None:
        target_n = max_pairs if max_pairs is not None else len(pool)
        n_factual = round(target_n * (300 / 650))
        n_refusal = round(target_n * (250 / 650))
        n_anti_refusal = max(0, target_n - n_factual - n_refusal)
        if target_n >= 3 and n_anti_refusal == 0:
            n_factual = max(1, n_factual - 1)
            n_anti_refusal = 1

    pairs: list[dict[str, str]] = []

    # 1. Faithfulness / numeric perturbation pairs
    for row in pool[:n_factual]:
        rejected = perturb_answer(row["answer"], rng)
        pairs.append(
            {
                "prompt": build_user_prompt(row["context"], row["question"]),
                "chosen": row["answer"],
                "rejected": rejected,
                "pair_type": "numeric_grounding",
                "ticker": row["ticker"],
            }
        )

    # 2. Context-mismatch refusal pairs
    refusal_source = pool[n_factual:] + pool[:n_factual]
    added_refusals = 0
    for row in refusal_source:
        if added_refusals >= n_refusal:
            break
        mismatch = _pick_mismatch_context(row, rows_by_ticker, other_tickers_map, rng)
        if mismatch is None:
            continue
        pairs.append(
            {
                "prompt": build_user_prompt(mismatch["context"], row["question"]),
                "chosen": REFUSAL_TEXT,
                "rejected": row["answer"],
                "pair_type": "mismatch_refusal",
                "ticker": row["ticker"],
            }
        )
        added_refusals += 1

    # 3. Anti-over-refusal pairs (in-context valid answer chosen, REFUSAL_TEXT rejected)
    anti_start = n_factual + n_refusal
    anti_source = pool[anti_start:] + pool[:anti_start]
    for row in anti_source[:n_anti_refusal]:
        pairs.append(
            {
                "prompt": build_user_prompt(row["context"], row["question"]),
                "chosen": row["answer"],
                "rejected": REFUSAL_TEXT,
                "pair_type": "anti_over_refusal",
                "ticker": row["ticker"],
            }
        )

    rng.shuffle(pairs)
    return pairs


def build_eval_set(
    test_rows: list[dict[str, str]],
    n_in_context: int = 200,
    n_mismatch: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build deterministic held-out eval set: in-context QA + cross-filing refusal traps."""
    rng = random.Random(seed)
    pool = list(test_rows)
    rng.shuffle(pool)

    rows_by_ticker: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in test_rows:
        rows_by_ticker[r["ticker"]].append(r)
    all_tickers = sorted(rows_by_ticker.keys())
    other_tickers_map = {t: [o for o in all_tickers if o != t] for t in all_tickers}

    eval_records: list[dict[str, Any]] = []
    for row in pool[:n_in_context]:
        eval_records.append(
            {
                "context": row["context"],
                "question": row["question"],
                "reference": row["answer"],
                "ticker": row["ticker"],
                "is_mismatch": False,
            }
        )

    mismatch_pool = pool[n_in_context:] + pool[:n_in_context]
    added = 0
    for row in mismatch_pool:
        if added >= n_mismatch:
            break
        mismatch = _pick_mismatch_context(row, rows_by_ticker, other_tickers_map, rng)
        if mismatch is None:
            continue
        eval_records.append(
            {
                "context": mismatch["context"],
                "question": row["question"],
                "reference": REFUSAL_TEXT,
                "ticker": row["ticker"],
                "is_mismatch": True,
            }
        )
        added += 1

    return eval_records


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_path


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_financial_qa_10k(dataset_name: str = "virattt/financial-qa-10K") -> list[dict[str, Any]]:
    """Load the HuggingFace SEC 10-K QA dataset lazily."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split="train")
    return [dict(row) for row in ds]


@app.command()
def main(
    dataset_name: str = typer.Option("virattt/financial-qa-10K", help="HuggingFace dataset ID."),
    output_dir: Annotated[
        Path, typer.Option(help="Output directory for JSONL files.")
    ] = Path("data/processed"),
    seed: int = typer.Option(42, help="Deterministic random seed."),
    sft_train_size: int = typer.Option(1500, help="Max SFT training samples."),
    sft_val_size: int = typer.Option(200, help="Max SFT validation samples."),
    dpo_train_size: int = typer.Option(650, help="Max DPO training preference pairs."),
    dpo_val_size: int = typer.Option(100, help="Max DPO validation preference pairs."),
    eval_in_context: int = typer.Option(200, help="Held-out in-context QA test samples."),
    eval_mismatch: int = typer.Option(50, help="Held-out mismatch refusal test traps."),
) -> None:
    """Download virattt/financial-qa-10K and build leak-free train/val/test JSONL splits."""
    console.print(f"[bold cyan]Loading dataset:[/bold cyan] {dataset_name}")
    rows = load_financial_qa_10k(dataset_name)
    train_rows, val_rows, test_rows = split_by_ticker(rows, seed=seed)

    sft_train = build_sft_records(train_rows, max_samples=sft_train_size, seed=seed)
    sft_val = build_sft_records(val_rows, max_samples=sft_val_size, seed=seed)
    dpo_train = build_dpo_pairs(train_rows, max_pairs=dpo_train_size, seed=seed)
    dpo_val = build_dpo_pairs(val_rows, max_pairs=dpo_val_size, seed=seed)
    eval_test = build_eval_set(
        test_rows,
        n_in_context=eval_in_context,
        n_mismatch=eval_mismatch,
        seed=seed,
    )

    write_jsonl(sft_train, output_dir / "sft_train.jsonl")
    write_jsonl(sft_val, output_dir / "sft_val.jsonl")
    write_jsonl(dpo_train, output_dir / "dpo_train.jsonl")
    write_jsonl(dpo_val, output_dir / "dpo_val.jsonl")
    write_jsonl(eval_test, output_dir / "eval_test.jsonl")

    console.print(
        f"[green]Done![/green] Wrote to {output_dir}: "
        f"sft_train={len(sft_train)}, sft_val={len(sft_val)}, "
        f"dpo_train={len(dpo_train)}, dpo_val={len(dpo_val)}, eval_test={len(eval_test)}"
    )


if __name__ == "__main__":
    app()
