.PHONY: dev test eval seed eval-agent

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
