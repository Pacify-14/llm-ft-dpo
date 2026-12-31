"""GPU precision auto-detection, quantization, LoRA config, and model loading helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ft_dpo.config import LoraConfigSpec, QuantizationConfig


@dataclass(frozen=True)
class PrecisionSettings:
    use_bf16: bool
    use_fp16: bool
    dtype_name: str


def detect_precision(preference: str = "auto") -> PrecisionSettings:
    """Auto-detect precision: fp16 on Turing T4 (sm_75), bf16 on Ampere+."""
    if preference == "bf16":
        return PrecisionSettings(use_bf16=True, use_fp16=False, dtype_name="bfloat16")
    if preference == "fp16":
        return PrecisionSettings(use_bf16=False, use_fp16=True, dtype_name="float16")

    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return PrecisionSettings(use_bf16=True, use_fp16=False, dtype_name="bfloat16")
    if torch.cuda.is_available():
        return PrecisionSettings(use_bf16=False, use_fp16=True, dtype_name="float16")
    return PrecisionSettings(use_bf16=False, use_fp16=False, dtype_name="float32")


def get_torch_dtype(precision: PrecisionSettings) -> Any:
    import torch

    return getattr(torch, precision.dtype_name)


def build_bnb_config(quant: QuantizationConfig, precision: PrecisionSettings) -> Any:
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=quant.load_in_4bit,
        bnb_4bit_quant_type=quant.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=quant.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=get_torch_dtype(precision),
    )


def build_lora_config(spec: LoraConfigSpec) -> Any:
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=spec.r,
        lora_alpha=spec.lora_alpha,
        lora_dropout=spec.lora_dropout,
        target_modules=spec.target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


def load_base_model_and_tokenizer(
    model_name: str,
    quant: QuantizationConfig,
    precision: PrecisionSettings,
    device_map: str | dict[str, Any] = "auto",
) -> tuple[Any, Any]:
    """Load tokenizer and 4-bit quantized causal LM ready for QLoRA training."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    import torch

    compute_dtype = get_torch_dtype(precision)
    model_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "torch_dtype": compute_dtype,
    }
    if quant.load_in_4bit:
        model_kwargs["quantization_config"] = build_bnb_config(quant, precision)

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if not precision.use_bf16:
        # Cast any remaining bfloat16 params/buffers (e.g. norms, embeddings) so
        # Turing (sm_75) GPUs never hit unsupported bf16 kernel errors.
        for param in model.parameters():
            if param.dtype == torch.bfloat16:
                param.data = param.data.to(compute_dtype)
        for buf in model.buffers():
            if buf.dtype == torch.bfloat16:
                buf.data = buf.data.to(compute_dtype)
    model.config.use_cache = False
    return model, tokenizer


def merge_and_save_adapter(
    model_name: str,
    adapter_dir: str | Path,
    output_dir: str | Path,
    precision: PrecisionSettings,
) -> Path:
    """Merge a trained LoRA adapter into the base model and save standalone weights."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=get_torch_dtype(precision),
        device_map="auto",
    )
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(str(out))
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer.save_pretrained(str(out))
    return out
