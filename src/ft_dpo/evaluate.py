"""Automated evaluation comparing Base vs. QLoRA SFT vs. QLoRA SFT+DPO."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from ft_dpo.config import QuantizationConfig
from ft_dpo.data_prep import load_jsonl
from ft_dpo.formatting import REFUSAL_TEXT, render_chat_prompt
from ft_dpo.metrics import score_predictions
from ft_dpo.modeling import detect_precision, load_base_model_and_tokenizer

app = typer.Typer(add_completion=False, help="Evaluate Base vs. SFT vs. SFT+DPO on 10-K test set.")
console = Console()


def _build_dry_run_fixture() -> list[dict[str, Any]]:
    return [
        {
            "context": "In FY2023, Acme Corp reported total revenue of $1.4B, a 14.2% increase year-over-year.",
            "question": "What was Acme Corp's total revenue and YoY growth in FY2023?",
            "reference": "Acme Corp reported total revenue of $1.4B in FY2023, up 14.2% year-over-year.",
            "is_mismatch": False,
        },
        {
            "context": "Operating cash flow reached $320 million during FY2023 compared to $280 million in FY2022.",
            "question": "What was operating cash flow in FY2023?",
            "reference": "Operating cash flow was $320 million in FY2023.",
            "is_mismatch": False,
        },
        {
            "context": "Beta Inc. manufactures industrial sensors across Europe and Asia.",
            "question": "What was Acme Corp's total revenue in FY2023?",
            "reference": REFUSAL_TEXT,
            "is_mismatch": True,
        },
        {
            "context": "Gamma Holdings issued $500 million in senior notes maturing in 2029.",
            "question": "How many retail stores did Delta Corp open in FY2023?",
            "reference": REFUSAL_TEXT,
            "is_mismatch": True,
        },
    ]


def _mock_predictions(test_records: list[dict[str, Any]], stage: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, rec in enumerate(test_records):
        mismatch = bool(rec["is_mismatch"])
        if stage == "base":
            pred = (
                "Revenue grew strongly according to industry trends."
                if not mismatch
                else "The company reported approximately $900 million in revenue."
            )
        elif stage == "sft":
            if mismatch:
                pred = REFUSAL_TEXT if idx % 2 == 0 else "They opened 12 stores in FY2023."
            else:
                pred = rec["reference"].replace("14.2%", "15.0%").replace("$320 million", "$320 million")
        else:  # sft_dpo
            pred = REFUSAL_TEXT if mismatch else rec["reference"]
        out.append({**rec, "prediction": pred})
    return out


def _generate_predictions(
    model: Any,
    tokenizer: Any,
    test_records: list[dict[str, Any]],
    max_input_length: int,
    max_new_tokens: int,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    import torch

    model.eval()
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    results: list[dict[str, Any]] = []
    try:
        for start in range(0, len(test_records), batch_size):
            batch = test_records[start : start + batch_size]
            prompts = [
                render_chat_prompt(
                    context=rec["context"],
                    question=rec["question"],
                    tokenizer=tokenizer,
                    add_generation_prompt=True,
                )
                for rec in batch
            ]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_length,
            ).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for rec, seq in zip(batch, output_ids, strict=True):
                prediction = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
                results.append({**rec, "prediction": prediction})
    finally:
        tokenizer.padding_side = original_padding_side
    return results


def _load_existing_comparison(results_dir: Path, dry_run: bool) -> dict[str, dict[str, Any]]:
    json_path = results_dir / "eval_comparison.json"
    if not json_path.exists():
        return {}
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(payload, dict) or payload.get("dry_run") != dry_run:
        return {}
    stages = payload.get("stages", {})
    return dict(stages) if isinstance(stages, dict) else {}


def _export_results(
    comparison: dict[str, dict[str, Any]],
    results_dir: Path,
    dry_run: bool,
) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "eval_comparison.json"
    csv_path = results_dir / "eval_summary.csv"

    payload = {"dry_run": dry_run, "stages": comparison}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = []
    for stage_name, metrics in comparison.items():
        rows.append(
            {
                "stage": stage_name,
                "rouge_l": metrics["rouge_l"],
                "token_f1": metrics["token_f1"],
                "numeric_exact_match": metrics["numeric_exact_match"],
                "mismatch_refusal_acc": metrics["mismatch_refusal_acc"],
                "n_in_context": metrics["n_in_context"],
                "n_numeric": metrics["n_numeric"],
                "n_mismatch": metrics["n_mismatch"],
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return json_path, csv_path


def _print_comparison_table(comparison: dict[str, dict[str, Any]]) -> None:
    table = Table(title="SEC 10-K Evaluation Comparison (Base vs. SFT vs. SFT+DPO)")
    table.add_column("Stage", style="cyan", no_wrap=True)
    table.add_column("ROUGE-L", justify="right")
    table.add_column("Token F1", justify="right")
    table.add_column("Numeric Exact-Match", justify="right")
    table.add_column("Mismatch Refusal Acc", justify="right")

    for stage_name, m in comparison.items():
        table.add_row(
            stage_name,
            f"{m['rouge_l']:.4f}",
            f"{m['token_f1']:.4f}",
            f"{m['numeric_exact_match']:.4f}",
            f"{m['mismatch_refusal_acc']:.4f}",
        )
    console.print(table)


@app.command()
def main(
    model_name: str = typer.Option("Qwen/Qwen2.5-3B-Instruct", help="Base HuggingFace model ID."),
    sft_adapter_dir: Annotated[
        Path | None, typer.Option(help="Path to saved SFT LoRA adapter.")
    ] = Path("outputs/sft_qwen25_3b/adapter"),
    dpo_adapter_dir: Annotated[
        Path | None, typer.Option(help="Path to saved DPO LoRA adapter.")
    ] = Path("outputs/dpo_qwen25_3b/adapter"),
    test_path: Annotated[
        Path, typer.Option(help="Held-out evaluation JSONL.")
    ] = Path("data/processed/eval_test.jsonl"),
    results_dir: Annotated[
        Path, typer.Option(help="Directory for JSON/CSV exports.")
    ] = Path("results"),
    max_input_length: int = typer.Option(1024, help="Max prompt token length."),
    max_new_tokens: int = typer.Option(160, help="Max generated tokens per sample."),
    batch_size: int = typer.Option(16, help="Batch size for left-padded generation."),
    precision: str = typer.Option("auto", help="auto, fp16, or bf16."),
    stages: str = typer.Option(
        "base,sft,sft_dpo", help="Comma-separated stages to evaluate."
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Run offline with mocked predictions."),
) -> None:
    """Run automated evaluation and export results/eval_comparison.json + CSV."""
    selected = [s.strip() for s in stages.split(",") if s.strip()]
    comparison = _load_existing_comparison(results_dir, dry_run=dry_run)
    missing = [s for s in selected if s not in comparison]
    if missing != selected:
        skipped = [s for s in selected if s in comparison]
        console.print(f"[yellow]Skipping already-evaluated stage(s):[/yellow] {', '.join(skipped)}")

    if dry_run:
        test_records = load_jsonl(test_path) if test_path.exists() else _build_dry_run_fixture()
        for stage_name in missing:
            scored = score_predictions(_mock_predictions(test_records, stage_name))
            comparison[stage_name] = scored
    elif missing:
        from peft import PeftModel

        test_records = load_jsonl(test_path)
        prec = detect_precision(precision)
        quant = QuantizationConfig(load_in_4bit=True)
        base_model, tokenizer = load_base_model_and_tokenizer(model_name, quant, prec)

        if "base" in missing:
            console.print("[cyan]Evaluating Base model...[/cyan]")
            preds = _generate_predictions(
                base_model, tokenizer, test_records, max_input_length, max_new_tokens, batch_size
            )
            comparison["base"] = score_predictions(preds)

        if "sft" in missing and sft_adapter_dir and sft_adapter_dir.exists():
            console.print(f"[cyan]Evaluating SFT adapter ({sft_adapter_dir})...[/cyan]")
            sft_model = PeftModel.from_pretrained(base_model, str(sft_adapter_dir))
            preds = _generate_predictions(
                sft_model, tokenizer, test_records, max_input_length, max_new_tokens, batch_size
            )
            comparison["sft"] = score_predictions(preds)
            base_model = sft_model.unload()

        if "sft_dpo" in missing and dpo_adapter_dir and dpo_adapter_dir.exists():
            console.print(f"[cyan]Evaluating SFT+DPO adapter ({dpo_adapter_dir})...[/cyan]")
            dpo_model = PeftModel.from_pretrained(base_model, str(dpo_adapter_dir))
            preds = _generate_predictions(
                dpo_model, tokenizer, test_records, max_input_length, max_new_tokens, batch_size
            )
            comparison["sft_dpo"] = score_predictions(preds)

    json_path, csv_path = _export_results(comparison, results_dir, dry_run=dry_run)
    _print_comparison_table(comparison)
    console.print(f"[green]Exported:[/green] {json_path} and {csv_path}")


if __name__ == "__main__":
    app()
