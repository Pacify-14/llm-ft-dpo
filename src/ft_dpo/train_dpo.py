"""Typer CLI for Stage 2: T4-optimized QLoRA DPO with PEFT-shared SFT reference adapter."""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console

from ft_dpo.config import DPOJobConfig, load_dpo_config
from ft_dpo.data_prep import load_jsonl
from ft_dpo.formatting import SYSTEM_PROMPT
from ft_dpo.modeling import detect_precision, load_base_model_and_tokenizer

app = typer.Typer(add_completion=False, help="Run QLoRA Direct Preference Optimization (DPO).")
console = Console()


def _format_dpo_dataset(records: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, str]]:
    formatted: list[dict[str, str]] = []
    for rec in records:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": str(rec["prompt"])},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        formatted.append(
            {
                "prompt": str(prompt),
                "chosen": str(rec["chosen"]).strip(),
                "rejected": str(rec["rejected"]).strip(),
            }
        )
    return formatted


def run_dpo(cfg: DPOJobConfig) -> Path:
    from datasets import Dataset
    from peft import PeftModel
    from trl import DPOConfig, DPOTrainer

    precision = detect_precision(cfg.precision)
    sft_dir = Path(cfg.sft_adapter_dir)
    if not sft_dir.exists():
        raise FileNotFoundError(
            f"SFT adapter directory not found: {sft_dir}. Run Stage 1 (train_sft.py) first."
        )

    console.print(
        f"[bold cyan]Starting QLoRA DPO[/bold cyan] | model={cfg.model_name} | "
        f"sft_adapter={sft_dir} | precision={precision.dtype_name} "
        f"(fp16={precision.use_fp16}, bf16={precision.use_bf16})"
    )

    base_model, tokenizer = load_base_model_and_tokenizer(
        model_name=cfg.model_name,
        quant=cfg.quantization,
        precision=precision,
    )

    dpo_config_fields = {f.name for f in dataclasses.fields(DPOConfig)}
    supports_adapter_names = (
        "model_adapter_name" in dpo_config_fields and "ref_adapter_name" in dpo_config_fields
    )

    if supports_adapter_names:
        # TRL 0.16–0.x: load SFT adapter twice onto the single 4-bit base model and
        # point DPOConfig at "train" (trainable) and "reference" (frozen).
        model = PeftModel.from_pretrained(
            base_model,
            str(sft_dir),
            is_trainable=True,
            adapter_name="train",
        )
        model.load_adapter(str(sft_dir), adapter_name="reference")
        train_adapter_name = "train"
    else:
        # TRL 1.x (e.g. 1.21+): load a single "default" SFT adapter; DPOTrainer with
        # ref_model=None automatically snapshots it into a frozen "ref" adapter on the
        # same 4-bit base model (and expects peft_config["default"]).
        model = PeftModel.from_pretrained(
            base_model,
            str(sft_dir),
            is_trainable=True,
        )
        train_adapter_name = "default"

    train_records = load_jsonl(cfg.dataset.train_path)
    val_records = load_jsonl(cfg.dataset.val_path)
    if cfg.dataset.max_train_samples:
        train_records = train_records[: cfg.dataset.max_train_samples]
    if cfg.dataset.max_val_samples:
        val_records = val_records[: cfg.dataset.max_val_samples]

    train_ds = Dataset.from_list(_format_dpo_dataset(train_records, tokenizer))
    val_ds = Dataset.from_list(_format_dpo_dataset(val_records, tokenizer))

    output_dir = Path(cfg.training.output_dir)
    adapter_dir = output_dir / "adapter"
    output_dir.mkdir(parents=True, exist_ok=True)

    dpo_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": cfg.training.num_train_epochs,
        "per_device_train_batch_size": cfg.training.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.training.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
        "learning_rate": cfg.training.learning_rate,
        "beta": cfg.training.beta,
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
    }
    if "warmup_ratio" in dpo_config_fields:
        dpo_kwargs["warmup_ratio"] = cfg.training.warmup_ratio
    else:
        dpo_kwargs["warmup_steps"] = cfg.training.warmup_ratio
    if "max_prompt_length" in dpo_config_fields:
        dpo_kwargs["max_prompt_length"] = cfg.training.max_prompt_length
    if supports_adapter_names:
        dpo_kwargs["model_adapter_name"] = "train"
        dpo_kwargs["ref_adapter_name"] = "reference"
    dpo_args = DPOConfig(**dpo_kwargs)

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    start = time.time()
    train_result = trainer.train()
    elapsed = round(time.time() - start, 2)

    trainer.model.set_adapter(train_adapter_name)
    trainer.model.save_pretrained(str(adapter_dir), selected_adapters=[train_adapter_name])
    tokenizer.save_pretrained(str(adapter_dir))

    metrics = {
        "stage": "dpo",
        "model_name": cfg.model_name,
        "sft_adapter_dir": str(sft_dir),
        "precision": precision.dtype_name,
        "beta": cfg.training.beta,
        "train_pairs": len(train_ds),
        "val_pairs": len(val_ds),
        "elapsed_seconds": elapsed,
        "train_metrics": train_result.metrics,
    }
    metrics_path = output_dir / "train_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    console.print(f"[green]DPO complete.[/green] Saved adapter -> {adapter_dir} | metrics -> {metrics_path}")
    return adapter_dir


@app.command()
def main(
    config: Annotated[
        Path, typer.Option(help="Path to DPO YAML config.")
    ] = Path("configs/dpo_t4.yaml"),
) -> None:
    """Run QLoRA DPO using a YAML configuration file."""
    cfg = load_dpo_config(config)
    run_dpo(cfg)


if __name__ == "__main__":
    app()
