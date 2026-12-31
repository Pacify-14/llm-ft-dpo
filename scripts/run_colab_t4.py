"""Single-command Colab/Kaggle T4 end-to-end runner.

Stages:
1. Install package dependencies (if requested)
2. Prepare zero-leakage SEC 10-K splits (data_prep)
3. Evaluate Base model
4. Train QLoRA SFT (train_sft) and evaluate
5. Train QLoRA DPO (train_dpo) with PEFT-shared SFT reference adapter and evaluate
6. Checkpoint results/ after each stage
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def _checkpoint_results(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_file():
            shutil.copy2(item, target)


def main() -> None:
    py = sys.executable
    results_dir = Path("results")
    ckpt_dir = Path("checkpoints/results")

    _run([py, "-m", "pip", "install", "-q", "-e", "."])
    if Path("data/processed/test.jsonl").exists() or Path("data/processed/eval_test.jsonl").exists():
        print("\n>>> Skipping data_prep (processed test set already exists).", flush=True)
    else:
        _run([py, "-m", "ft_dpo.data_prep"])

    _run([py, "-m", "ft_dpo.evaluate", "--stages", "base"])
    _checkpoint_results(results_dir, ckpt_dir)

    sft_adapter = Path("outputs/sft_qwen25_3b/adapter")
    if sft_adapter.exists():
        print(f"\n>>> Skipping train_sft ({sft_adapter} already exists).", flush=True)
    else:
        _run([py, "-m", "ft_dpo.train_sft", "--config", "configs/sft_t4.yaml"])

    _run([py, "-m", "ft_dpo.evaluate", "--stages", "base,sft"])
    _checkpoint_results(results_dir, ckpt_dir)

    _run([py, "-m", "ft_dpo.train_dpo", "--config", "configs/dpo_t4.yaml"])
    _run([py, "-m", "ft_dpo.evaluate", "--stages", "base,sft,sft_dpo"])
    _checkpoint_results(results_dir, ckpt_dir)

    print("\nPipeline complete! Final outputs are in results/eval_comparison.json and results/eval_summary.csv.")


if __name__ == "__main__":
    main()
