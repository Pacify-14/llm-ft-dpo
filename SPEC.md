# SPEC: `llm-ft-dpo` — T4-Optimized QLoRA SFT + DPO Alignment Pipeline on Real SEC 10-K Filings

## 1. Objective
Build a reproducible, production-grade LLM post-training pipeline that fine-tunes **`Qwen/Qwen2.5-3B-Instruct`** (ungated, Apache 2.0) on real **SEC 10-K financial filings** (`virattt/financial-qa-10K`) and proves measurable gains across three stages:
1. **Stage 0 — Base Model Baseline:** Evaluate `Qwen/Qwen2.5-3B-Instruct` zero-shot on a deterministic held-out test split (200 in-context 10-K QA samples + 50 context-mismatch refusal traps).
2. **Stage 1 — QLoRA SFT (`src/ft_dpo/train_sft.py`):** 4-bit NF4 QLoRA Supervised Fine-Tuning (TRL `SFTTrainer` + `SFTConfig` + `PEFT`) for concise, analyst-grade, context-grounded financial QA.
3. **Stage 2 — QLoRA DPO (`src/ft_dpo/train_dpo.py`):** Direct Preference Optimization (TRL `DPOTrainer` + `DPOConfig`, `ref_model=None` with PEFT adapter sharing to fit in 16 GB VRAM) using verifiable preference pairs (`chosen` = accurate grounded 10-K answer or correct refusal on mismatched filing; `rejected` = numerically perturbed/hallucinated answer or ungrounded guess on mismatched filing).
4. **Stage 3 — Automated Evaluation & Comparison (`src/ft_dpo/evaluate.py`):** Evaluates Base vs. SFT vs. SFT+DPO on the exact same held-out test set across **ROUGE-L**, **Token F1**, **Numeric Exact-Match Accuracy** (dollar/percentage/year extraction fidelity), and **Mismatch Refusal Accuracy**, exporting `results/eval_comparison.json` and `results/eval_summary.csv`.

## 2. Tech Stack & Free NVIDIA T4 (16 GB VRAM) Constraints
- **Python 3.12+**, managed via `uv` + `pyproject.toml`.
- **Core packages:** `torch`, `transformers`, `datasets`, `peft`, `trl>=0.16`, `bitsandbytes`, `accelerate`, `pydantic>=2.9`, `pyyaml`, `typer`, `rich`, `rouge-score`, `numpy`, `pandas`.
- **Dev packages:** `pytest`, `ruff`.
- **Critical T4 Hardware Rules (NVIDIA Turing `sm_75`):**
  - T4 does **NOT** support `bf16` natively: always auto-detect GPU capability (`torch.cuda.is_bf16_supported()`) and default to **`fp16=True` + `bnb_4bit_compute_dtype=torch.float16`** on T4 (using `bf16` only on Ampere+).
  - Use `optim="paged_adamw_8bit"`, `gradient_checkpointing=True`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`, and `max_length=1024`.
  - For DPO, pass `ref_model=None` with PEFT enabled so TRL shares the frozen 4-bit base model as the reference policy (never load two full copies of the model into 16 GB VRAM).
  - Keep training budgets fast and Colab/Kaggle-safe via YAML configs (`configs/sft_t4.yaml`: 1,500 train samples / 2 epochs; `configs/dpo_t4.yaml`: 800 preference pairs / 1 epoch, `beta=0.1`, `learning_rate=5e-5` with LoRA).

## 3. Repository Structure
```text
llm-ft-dpo/
├── .gitignore                  # .venv, __pycache__, outputs/, checkpoints/, data/processed/, .env
├── pyproject.toml
├── Makefile                    # prepare-data, train-sft, train-dpo, eval, test, lint
├── configs/
│   ├── sft_t4.yaml             # QLoRA r=16, alpha=32, all-linear, lr=2e-4, fp16 auto, 1500 samples
│   └── dpo_t4.yaml             # DPO beta=0.1, lr=5e-5, max_length=1024, max_prompt_length=768, 800 pairs
├── src/ft_dpo/
│   ├── __init__.py
│   ├── config.py               # Pydantic v2 YAML config loaders (SFTJobConfig, DPOJobConfig, EvalConfig)
│   ├── formatting.py           # Strict chat prompt templates (system + 10-K context + question), refusal phrasing constant
│   ├── data_prep.py            # Loads virattt/financial-qa-10K, deterministic ticker/row split (no leakage), builds SFT JSONL, DPO preference pairs (numeric perturbation + cross-filing mismatch refusal pairs), and held-out test set
│   ├── metrics.py              # Pure-Python deterministic metrics: ROUGE-L, Token F1, regex numeric extractor & exact-match scorer, refusal detector
│   ├── modeling.py             # GPU precision auto-detect (fp16 on T4, bf16 on Ampere+), BitsAndBytesConfig, LoraConfig, adapter merge helper
│   ├── train_sft.py            # Typer CLI for QLoRA SFT using TRL SFTTrainer + SFTConfig, saves adapter + train_metrics.json
│   ├── train_dpo.py            # Typer CLI for QLoRA DPO starting from SFT adapter using TRL DPOTrainer + DPOConfig, saves adapter + train_metrics.json
│   └── evaluate.py             # Runs Base vs. SFT vs. SFT+DPO inference on held-out test set (with --dry-run offline mode), writes results/eval_comparison.json + Markdown table
├── scripts/
│   └── run_colab_t4.py         # Single-command Colab/Kaggle T4 runner: installs repo, prepares data, runs Base eval -> SFT -> SFT eval -> DPO -> DPO eval, checkpoints results/ after every stage
├── results/
│   └── .gitkeep                # Populated with real T4 eval_comparison.json & training curves after Colab run
├── .github/workflows/
│   └── ci.yml                  # Runs ruff + pytest (100% CPU/offline) on every push/PR
├── tests/
│   ├── test_data_prep.py       # Tests deterministic splitting (zero train/test overlap), DPO pair schema, numeric perturbation & mismatch pair generation (on tiny in-memory fixture, no HF download)
│   ├── test_metrics.py         # Tests numeric extraction ($1.4B, 14.2%, FY2023), exact-match scoring, ROUGE-L, Token F1, and refusal detection
│   ├── test_config_and_cli.py  # Validates configs/sft_t4.yaml & configs/dpo_t4.yaml via Pydantic + runs evaluate.py --dry-run offline
└── README.md                   # Architecture diagram (Base -> QLoRA SFT -> DPO), T4 VRAM math (NF4 + PEFT ref sharing), Colab/Kaggle quickstart, placeholder Base vs SFT vs DPO comparison table
```

## 4. Core Implementation Requirements
### A. Zero-Leakage Data Pipeline (`data_prep.py`)
- Source dataset: `virattt/financial-qa-10K` (columns: `question`, `answer`, `context`, `ticker`, `filing`).
- Split deterministically by `seed=42` into `train`, `val`, and `test` **grouped by `ticker`** (or verified zero duplicate `question`/`context` overlap) so the held-out test set evaluates generalization to unseen filings.
- **DPO Preference Pair Construction (100% deterministic, zero paid API calls):**
  - **50% Faithfulness / Numeric Grounding pairs:** `chosen` = ground-truth 10-K answer; `rejected` = deterministic numeric/entity-perturbed or overly verbose ungrounded variant (e.g., shifting extracted figures by ±15–40% or injecting unsupported speculation) so DPO explicitly penalizes number hallucination.
  - **50% Context-Mismatch Refusal pairs:** Pair a question with a *different* company's 10-K context; `chosen` = explicit standardized refusal (`"The provided 10-K excerpt does not contain sufficient information to answer this question."`); `rejected` = answering anyway with the original ungrounded answer.

### B. Deterministic Financial Metrics (`metrics.py`)
- **Numeric Exact-Match:** Extract normalized numbers (handling `$`, `%`, `,`, `million`/`billion` suffixes) from ground-truth and predicted answers; score exact match on queries that contain numeric facts.
- **ROUGE-L & Token F1:** Computed on in-context answered queries.
- **Mismatch Refusal Accuracy:** Fraction of context-mismatch test cases where the model triggers the refusal detector instead of hallucinating.

### C. Offline CPU-Only Tests & CI
- Every unit test in `tests/` MUST run 100% offline on CPU in <5 seconds (no HuggingFace dataset/model downloads, no GPU required).
- `uv run python -m ft_dpo.evaluate --dry-run` validates the full evaluation and report-generation pipeline offline using mocked predictions.

## 5. Acceptance Criteria (Must Pass Before Finishing)
1. `uv run pytest -v` passes 100% offline on CPU in <5 seconds.
2. `uv run ruff check src tests scripts` passes cleanly.
3. `uv run python -m ft_dpo.evaluate --dry-run` runs cleanly and prints the comparison table.
4. `.github/workflows/ci.yml` is valid YAML and runs `ruff`, `pytest`, and `--dry-run`.
