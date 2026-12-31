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

T4 (Turing `sm_75`) lacks native `bf16`, so `modeling.py` checks `torch.cuda.get_device_capability(0)[0] >= 8`, defaults to **`fp16` + `bnb_4bit_compute_dtype=torch.float16`** on T4 (`bf16` on Ampere+), and casts any leftover `bfloat16` parameters/buffers to `compute_dtype`.

| Component | SFT (`train_sft.py`) | DPO (`train_dpo.py`) |
| --- | --- | --- |
| Base model (`Qwen2.5-3B-Instruct`, 4-bit NF4 + double quant) | ~2.1 GB | ~2.1 GB (shared!) |
| LoRA adapters (`r=16`, `alpha=32`, `all-linear`) | ~0.1 GB | ~0.2 GB (policy + frozen SFT ref) |
| Optimizer (`paged_adamw_8bit`) | ~0.1 GB | ~0.1 GB |
| Activations + grads (`bs=2`, `accum=8`, `grad_ckpt=True`, `max_length=1024`) | ~3.5–5.5 GB | ~4.5–7.5 GB |
| **Estimated Peak VRAM** | **~6–8 GB** | **~7–10 GB** |

In `train_dpo.py`, `ref_model=None` keeps a single 4-bit base model in VRAM: on TRL `1.x` (`1.21+`), a single `"default"` SFT adapter is loaded and TRL automatically snapshots it into a frozen `"ref"` adapter; on TRL `0.16–0.x`, `"train"` and `"reference"` adapters are loaded explicitly with `model_adapter_name` and `ref_adapter_name`.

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

## Final 3-Stage Benchmark Table (Kaggle T4)

Measured on the deterministic zero-leakage held-out test split ([results/eval_comparison.json](results/eval_comparison.json), `n_in_context=200`, `n_numeric=129`, `n_mismatch=50`):

| Model Stage | ROUGE-L | Token F1 | Numeric EM | Mismatch Refusal Acc |
| --- | :---: | :---: | :---: | :---: |
| `base` (`Qwen2.5-3B-Instruct`) | 0.4635 | 0.5129 | 0.8372 | 1.0000 |
| `sft` (+ QLoRA SFT) | 0.6533 | 0.6938 | 0.7442 | 0.0000 |
| `sft_dpo` (+ Calibrated QLoRA DPO) | **0.6543** | **0.6973** | 0.7752 | **0.9800** |

## Training Efficiency Summary (Kaggle T4, `float16`, NF4 4-bit)

From [results/sft_train_metrics.json](results/sft_train_metrics.json) and [results/dpo_train_metrics.json](results/dpo_train_metrics.json):

| Stage | Dataset Split | Epochs | Key Hyperparams | Train Loss | Elapsed Time | Throughput |
| --- | --- | :---: | --- | :---: | :---: | :---: |
| SFT | 1,500 train / 200 val samples | 2 | `lr=2e-4`, `r=16`, `alpha=32` | 0.7171 | 1316.25s | 2.28 samples/s |
| DPO | 650 train / 100 val pairs | 1 | `lr=2e-5`, `beta=0.15` | 0.2402 | 610.92s | 1.065 samples/s |

## DPO Calibration & Ablation Table

| DPO Run | Hyperparameters | Pairs | ROUGE-L | Numeric EM | Refusal Acc | Outcome |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| Naive | `lr=5e-5`, `beta=0.1` | 800 | 0.1552 | — | 1.0000 | Over-refusal collapse (likelihood displacement) |
| Conservative | `lr=8e-6`, `beta=0.3` | 700 | 0.6561 | — | 0.1200 | No collapse, under-corrected refusal |
| **Calibrated** | **`lr=2e-5`, `beta=0.15`** | **650** | **0.6543** | **0.7752** | **0.9800** | Strong QA fidelity + near-perfect refusal |

## Engineering Notes

- **Turing (`sm_75`) `fp16` casting:** Checking `torch.cuda.get_device_capability(0)[0] >= 8` (rather than trusting `is_bf16_supported()`) and casting leftover `bfloat16` parameters/buffers to `float16` prevents unsupported `bf16` kernel failures on free T4 GPUs.
- **SFT alignment tax:** QLoRA SFT sharply boosts in-context style and grounding (`ROUGE-L` 0.4635 → 0.6533, `Token F1` 0.5129 → 0.6938), but because SFT only sees answered examples, it drops `Mismatch Refusal Acc` from 1.0000 → 0.0000 and dips `Numeric EM` (0.8372 → 0.7442).
- **DPO likelihood displacement:** At `lr=5e-5, beta=0.1`, pushing down ungrounded answers on mismatched filings caused `REFUSAL_TEXT` probability to dominate across *in-context* prompts too (`ROUGE-L` collapsed to 0.1552). Tightening KL regularization (`beta=0.3, lr=8e-6`) avoided collapse but under-corrected refusal (`0.1200`).
- **Anti-over-refusal pair balancing:** Rebalancing the training set to **300 `numeric_grounding` + 250 `mismatch_refusal` + 100 `anti_over_refusal` = 650 pairs** (where `anti_over_refusal` pairs valid in-context answers as `chosen` against `REFUSAL_TEXT` as `rejected`) with `lr=2e-5, beta=0.15` recovered **0.9800** mismatch refusal accuracy while preserving `ROUGE-L` (**0.6543**), raising `Token F1` (**0.6973**), and recovering `Numeric EM` (0.7442 → **0.7752**).
