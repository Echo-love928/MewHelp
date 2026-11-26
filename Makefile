.PHONY: dev test eval

dev:
	bash scripts/dev.sh

test:
	uv run --locked pytest -v

eval:
	uv run --locked python -X utf8 scripts/eval_extract.py
