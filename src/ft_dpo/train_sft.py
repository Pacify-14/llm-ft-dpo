"""Typer CLI for Stage 1: T4-optimized QLoRA SFT using TRL SFTTrainer."""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console

from ft_dpo.config import SFTJobConfig, load_sft_config
from ft_dpo.data_prep import load_jsonl
from ft_dpo.modeling import (
    build_lora_config,
    detect_precision,
    load_base_model_and_tokenizer,
)

app = typer.Typer(add_completion=False, help="Run QLoRA Supervised Fine-Tuning (SFT).")
console = Console()


def _format_sft_dataset(records: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, str]]:
    formatted: list[dict[str, str]] = []
    for rec in records:
        text = tokenizer.apply_chat_template(
            rec["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        formatted.append({"text": str(text)})
    return formatted


def run_sft(cfg: SFTJobConfig) -> Path:
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    precision = detect_precision(cfg.precision)
    console.print(
        f"[bold cyan]Starting QLoRA SFT[/bold cyan] | model={cfg.model_name} | "
        f"precision={precision.dtype_name} (fp16={precision.use_fp16}, bf16={precision.use_bf16})"
    )

    model, tokenizer = load_base_model_and_tokenizer(
        model_name=cfg.model_name,
        quant=cfg.quantization,
        precision=precision,
    )
    lora_config = build_lora_config(cfg.lora)

    train_records = load_jsonl(cfg.dataset.train_path)
    val_records = load_jsonl(cfg.dataset.val_path)
    if cfg.dataset.max_train_samples:
        train_records = train_records[: cfg.dataset.max_train_samples]
    if cfg.dataset.max_val_samples:
        val_records = val_records[: cfg.dataset.max_val_samples]

    train_ds = Dataset.from_list(_format_sft_dataset(train_records, tokenizer))
    val_ds = Dataset.from_list(_format_sft_dataset(val_records, tokenizer))

    output_dir = Path(cfg.training.output_dir)
    adapter_dir = output_dir / "adapter"
    output_dir.mkdir(parents=True, exist_ok=True)

    sft_config_fields = {f.name for f in dataclasses.fields(SFTConfig)}
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": cfg.training.num_train_epochs,
        "per_device_train_batch_size": cfg.training.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.training.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
        "learning_rate": cfg.training.learning_rate,
        "lr_scheduler_type": cfg.training.lr_scheduler_type,
        "weight_decay": cfg.training.weight_decay,
        "optim": cfg.training.optim,
        "gradient_checkpointing": cfg.training.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_length": cfg.training.max_length,
        "fp16": precision.use_fp16,
        "bf16": precision.use_bf16,
        "logging_steps": cfg.training.logging_steps,
        "save_strategy": cfg.training.save_strategy,
        "eval_strategy": cfg.training.eval_strategy,
        "report_to": cfg.training.report_to,
        "seed": cfg.seed,
        "dataset_text_field": "text",
    }
    if "warmup_ratio" in sft_config_fields:
        sft_kwargs["warmup_ratio"] = cfg.training.warmup_ratio
    else:
        sft_kwargs["warmup_steps"] = cfg.training.warmup_ratio
    sft_args = SFTConfig(**sft_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    start = time.time()
    train_result = trainer.train()
    elapsed = round(time.time() - start, 2)

    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics = {
        "stage": "sft",
        "model_name": cfg.model_name,
        "precision": precision.dtype_name,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "elapsed_seconds": elapsed,
        "train_metrics": train_result.metrics,
    }
    metrics_path = output_dir / "train_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    console.print(f"[green]SFT complete.[/green] Saved adapter -> {adapter_dir} | metrics -> {metrics_path}")
    return adapter_dir


@app.command()
def main(
    config: Annotated[
        Path, typer.Option(help="Path to SFT YAML config.")
    ] = Path("configs/sft_t4.yaml"),
) -> None:
    """Run QLoRA SFT using a YAML configuration file."""
    cfg = load_sft_config(config)
    run_sft(cfg)


if __name__ == "__main__":
    app()
