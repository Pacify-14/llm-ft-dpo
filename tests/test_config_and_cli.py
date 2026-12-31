"""Offline tests validating YAML configs and evaluate.py --dry-run CLI."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from ft_dpo.config import load_dpo_config, load_sft_config
from ft_dpo.evaluate import app as eval_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sft_and_dpo_configs_validate() -> None:
    sft_cfg = load_sft_config(REPO_ROOT / "configs" / "sft_t4.yaml")
    dpo_cfg = load_dpo_config(REPO_ROOT / "configs" / "dpo_t4.yaml")

    assert sft_cfg.lora.r == 16
    assert sft_cfg.lora.lora_alpha == 32
    assert sft_cfg.training.max_length == 1024
    assert sft_cfg.training.optim == "paged_adamw_8bit"
    assert sft_cfg.training.save_strategy == "no"

    assert dpo_cfg.training.beta == 0.15
    assert dpo_cfg.training.learning_rate == 2e-5
    assert dpo_cfg.training.max_length == 1024
    assert dpo_cfg.training.max_prompt_length == 768
    assert dpo_cfg.training.save_strategy == "no"
    assert dpo_cfg.dataset.max_train_samples == 650


def test_evaluate_dry_run_offline(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        eval_app,
        [
            "--dry-run",
            "--results-dir",
            str(tmp_path),
            "--test-path",
            str(tmp_path / "nonexistent.jsonl"),
        ],
    )
    assert result.exit_code == 0, result.output
    json_path = tmp_path / "eval_comparison.json"
    csv_path = tmp_path / "eval_summary.csv"
    assert json_path.exists()
    assert csv_path.exists()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["dry_run"] is True
    assert set(payload["stages"].keys()) == {"base", "sft", "sft_dpo"}
    assert payload["stages"]["sft_dpo"]["mismatch_refusal_acc"] == 1.0
    assert payload["stages"]["sft_dpo"]["numeric_exact_match"] == 1.0
