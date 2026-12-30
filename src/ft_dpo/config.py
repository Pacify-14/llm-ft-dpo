"""Pydantic v2 configuration schemas and YAML loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class DatasetConfig(BaseModel):
    train_path: str
    val_path: str
    max_train_samples: int | None = Field(default=None, gt=0)
    max_val_samples: int | None = Field(default=None, gt=0)


class LoraConfigSpec(BaseModel):
    r: int = Field(default=16, gt=0)
    lora_alpha: int = Field(default=32, gt=0)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: str | list[str] = "all-linear"


class QuantizationConfig(BaseModel):
    load_in_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True


class SFTTrainingConfig(BaseModel):
    output_dir: str = "outputs/sft_qwen25_3b"
    num_train_epochs: float = Field(default=2, gt=0)
    per_device_train_batch_size: int = Field(default=2, gt=0)
    per_device_eval_batch_size: int = Field(default=2, gt=0)
    gradient_accumulation_steps: int = Field(default=8, gt=0)
    learning_rate: float = Field(default=2.0e-4, gt=0)
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    optim: str = "paged_adamw_8bit"
    gradient_checkpointing: bool = True
    max_length: int = Field(default=1024, gt=0)
    logging_steps: int = Field(default=10, gt=0)
    save_strategy: str = "no"
    eval_strategy: str = "epoch"
    report_to: str = "none"


class DPOTrainingConfig(BaseModel):
    output_dir: str = "outputs/dpo_qwen25_3b"
    num_train_epochs: float = Field(default=1, gt=0)
    per_device_train_batch_size: int = Field(default=2, gt=0)
    per_device_eval_batch_size: int = Field(default=2, gt=0)
    gradient_accumulation_steps: int = Field(default=8, gt=0)
    learning_rate: float = Field(default=5.0e-5, gt=0)
    beta: float = Field(default=0.1, gt=0)
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    optim: str = "paged_adamw_8bit"
    gradient_checkpointing: bool = True
    max_length: int = Field(default=1024, gt=0)
    max_prompt_length: int = Field(default=768, gt=0)
    logging_steps: int = Field(default=10, gt=0)
    save_strategy: str = "no"
    eval_strategy: str = "epoch"
    report_to: str = "none"


class SFTJobConfig(BaseModel):
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    seed: int = 42
    precision: Literal["auto", "fp16", "bf16"] = "auto"
    dataset: DatasetConfig
    lora: LoraConfigSpec = Field(default_factory=LoraConfigSpec)
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    training: SFTTrainingConfig = Field(default_factory=SFTTrainingConfig)


class DPOJobConfig(BaseModel):
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    sft_adapter_dir: str = "outputs/sft_qwen25_3b/adapter"
    seed: int = 42
    precision: Literal["auto", "fp16", "bf16"] = "auto"
    dataset: DatasetConfig
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    training: DPOTrainingConfig = Field(default_factory=DPOTrainingConfig)


class EvalConfig(BaseModel):
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    sft_adapter_dir: str | None = "outputs/sft_qwen25_3b/adapter"
    dpo_adapter_dir: str | None = "outputs/dpo_qwen25_3b/adapter"
    test_path: str = "data/processed/eval_test.jsonl"
    results_dir: str = "results"
    max_new_tokens: int = Field(default=192, gt=0)
    max_input_length: int = Field(default=1024, gt=0)
    precision: Literal["auto", "fp16", "bf16"] = "auto"
    dry_run: bool = False


def _read_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def load_sft_config(path: str | Path) -> SFTJobConfig:
    return SFTJobConfig.model_validate(_read_yaml(path))


def load_dpo_config(path: str | Path) -> DPOJobConfig:
    return DPOJobConfig.model_validate(_read_yaml(path))


def load_eval_config(path: str | Path) -> EvalConfig:
    return EvalConfig.model_validate(_read_yaml(path))
