# `llm-ft-dpo` — T4-Optimized QLoRA SFT + DPO Alignment on SEC 10-K Filings

Reproducible post-training pipeline that aligns **`Qwen/Qwen2.5-3B-Instruct`** (Apache 2.0, ungated) on real SEC 10-K filings (`virattt/financial-qa-10K`) for faithful, numerically accurate financial QA and reliable refusal on mismatched filings — engineered to fit comfortably inside a free **NVIDIA T4 (16 GB VRAM)**.

## Pipeline Architecture

```mermaid
flowchart LR
    A["virattt/financial-qa-10K"] --> B["Ticker-Grouped Zero-Leakage Split"]
    B --> C["Stage 0: Base Model Eval"]
    B --> D["Stage 1: QLoRA SFT\n(4-bit NF4, fp16, r=16)"]
    D --> E["SFT Eval"]
    D --> F["Stage 2: QLoRA DPO\n(train + reference adapters\non shared 4-bit base)"]
    F --> G["Stage 3: SFT+DPO Eval"]
    C --> H["results/eval_comparison.json\nresults/eval_summary.csv"]
    E --> H
    G --> H
```

## T4 (16 GB VRAM) Memory Budget

T4 (Turing `sm_75`) lacks native `bf16`, so `modeling.py` auto-detects `torch.cuda.is_bf16_supported()` and defaults to **`fp16` + `bnb_4bit_compute_dtype=torch.float16`** on T4 (`bf16` on Ampere+):

| Component | SFT (`train_sft.py`) | DPO (`train_dpo.py`) |
| --- | --- | --- |
| Base model (`Qwen2.5-3B-Instruct`, 4-bit NF4 + double quant) | ~2.1 GB | ~2.1 GB (shared!) |
| LoRA adapters (`r=16`, `alpha=32`, `all-linear`) | ~0.1 GB | ~0.2 GB (`train` + frozen `reference`) |
| Optimizer (`paged_adamw_8bit`) | ~0.1 GB | ~0.1 GB |
| Activations + grads (`bs=2`, `accum=8`, `grad_ckpt=True`, `max_length=1024`) | ~3.5–5.5 GB | ~4.5–7.5 GB |
| **Estimated Peak VRAM** | **~6–8 GB** | **~7–10 GB** |

In `train_dpo.py`, the SFT LoRA adapter is loaded **twice** onto the single frozen 4-bit base model (`adapter_name="train"` trainable + `adapter_name="reference"` frozen) with `ref_model=None`, `model_adapter_name="train"`, and `ref_adapter_name="reference"` in `DPOConfig`. This evaluates the **true SFT reference policy** without loading a second base model into VRAM.

## Quickstart

### Local (CPU-only tests, lint, dry-run evaluation)
```bash
uv sync --dev
make lint
make test
make eval-dry
```

### Colab / Kaggle T4 End-to-End Run
```bash
python scripts/run_colab_t4.py
```

### Individual Stages
```bash
make prepare-data
make train-sft
make train-dpo
make eval
```

## Evaluation Results (Base vs. SFT vs. SFT+DPO)

> *Placeholder table — run `scripts/run_colab_t4.py` on a T4 GPU to populate `results/eval_comparison.json` and `results/eval_summary.csv` with measured numbers.*

| Model Stage | ROUGE-L | Token F1 | Numeric Exact-Match | Mismatch Refusal Acc |
| --- | :---: | :---: | :---: | :---: |
| Base (`Qwen2.5-3B-Instruct`) | *TBD* | *TBD* | *TBD* | *TBD* |
| + QLoRA SFT | *TBD* | *TBD* | *TBD* | *TBD* |
| + QLoRA DPO | *TBD* | *TBD* | *TBD* | *TBD* |
