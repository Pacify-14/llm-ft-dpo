.PHONY: prepare-data train-sft train-dpo eval eval-dry test lint

prepare-data:
	uv run python -m ft_dpo.data_prep

train-sft:
	uv run python -m ft_dpo.train_sft --config configs/sft_t4.yaml

train-dpo:
	uv run python -m ft_dpo.train_dpo --config configs/dpo_t4.yaml

eval:
	uv run python -m ft_dpo.evaluate

eval-dry:
	uv run python -m ft_dpo.evaluate --dry-run

test:
	uv run pytest -v

lint:
	uv run ruff check src tests scripts
