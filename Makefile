.PHONY: dev test eval seed eval-agent
.PHONY: kb-init kb-preview kb-build kb-vectorize seed-conv kb-mine kb-reset smoke-embed eval-retrieval eval-mining

dev:
	bash scripts/dev.sh

test:
	uv run --locked pytest -v

eval:
	uv run --locked python -X utf8 scripts/eval_extract.py

seed:
	docker compose exec -T mysql mysql -uroot -proot mewhelp -e 'source /docker-entrypoint-initdb.d/ch02-seed.sql'

eval-agent:
	uv run --locked python -X utf8 scripts/eval_agent.py

kb-init:
	uv run --locked python -X utf8 -m scripts.kb_sql schema

kb-preview:
	uv run --locked python -X utf8 -m scripts.show_kb

kb-build:
	uv run --locked python -X utf8 -m scripts.build_kb

kb-vectorize:
	uv run --locked python -X utf8 -m scripts.vectorize_kb

seed-conv:
	uv run --locked python -X utf8 -m scripts.kb_sql seed

kb-mine:
	uv run --locked python -X utf8 -m scripts.mine_knowledge

kb-reset:
	uv run --locked python -X utf8 -m scripts.reset_kb

smoke-embed:
	uv run --locked python -X utf8 -m scripts.smoke_embed

eval-retrieval:
	uv run --locked python -X utf8 -m scripts.eval_retrieval

eval-mining:
	uv run --locked python -X utf8 -m scripts.eval_mining
