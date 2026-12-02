.PHONY: dev test eval seed eval-agent
.PHONY: kb-init kb-preview kb-build kb-vectorize seed-conv kb-mine kb-reset smoke-embed eval-retrieval eval-mining
.PHONY: milvus-up milvus-down smoke-rag rag-init eval-rag eval-check judge-check
.PHONY: smoke-langgraph demo-ch05 eval-intent eval-ch05
.PHONY: smoke-interrupt eval-coref eval-expand eval-ch06
.PHONY: eval-ch07
.PHONY: mcp-up mcp-down eval-ch08
.PHONY: langfuse-up langfuse-down flywheel-schema flywheel flywheel-samples calibrate-confidence eval-flywheel cost-report
.PHONY: ch10-schema ch10-golden ch10-corpus ch10-dataset ch10-dataset-rebuild ch10-train ch10-eval
.PHONY: ch10-export ch10-threshold-scan classifier-up classifier-down classify-pool

dev:
	bash scripts/dev.sh

ch10-schema:
	uv run --locked python -X utf8 -m scripts.kb_sql topics

ch10-golden:
	uv run --locked python -X utf8 -m scripts.ch10.validate_golden

ch10-corpus:
	uv run --locked python -X utf8 -m scripts.ch10.build_corpus

ch10-dataset:
	uv run --locked python -X utf8 -m scripts.ch10.build_dataset

ch10-dataset-rebuild:
	uv run --locked python -X utf8 -m scripts.ch10.build_dataset --rebuild --reviewed

ch10-train:
	uv run --locked --group ml python -X utf8 -m scripts.ch10.train

ch10-eval:
	uv run --locked --group ml python -X utf8 -m scripts.ch10.evaluate

ch10-export:
	uv run --locked --group ml python -X utf8 -m scripts.ch10.export_onnx

ch10-threshold-scan:
	uv run --locked --group classifier python -X utf8 -m scripts.ch10.scan_threshold_replay

classifier-up:
	uv run --locked --group classifier python -X utf8 -m scripts.ch10.classifier_service up

classifier-down:
	uv run --locked python -X utf8 -m scripts.ch10.classifier_service down

classify-pool:
	uv run --locked python -X utf8 -m scripts.ch10.classify_pool $(if $(filter 1,$(FORCE)),--force,)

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

milvus-up:
	docker compose up -d --wait etcd minio milvus-standalone

milvus-down:
	docker compose stop milvus-standalone minio etcd

smoke-rag:
	uv run --locked python -X utf8 -m scripts.smoke_milvus_bm25
	uv run --locked python -X utf8 -m scripts.smoke_rerank

rag-init:
	uv run --locked python -X utf8 -m scripts.kb_sql rag

eval-rag:
	uv run --locked python -X utf8 -m scripts.eval_ch04

eval-check:
	uv run --locked python -X utf8 -m scripts.validate_eval_ch04

judge-check:
	uv run --locked python -X utf8 -m scripts.judge_check

smoke-langgraph:
	uv run --locked python -X utf8 -m scripts.smoke_langgraph

smoke-interrupt:
	uv run --locked python -X utf8 -m scripts.smoke_interrupt

demo-ch05:
	uv run --locked python -X utf8 -m scripts.bare_agent_loop

eval-intent:
	uv run --locked python -X utf8 -m scripts.eval_intent

eval-coref:
	uv run --locked python -X utf8 -m scripts.eval_coref

eval-expand:
	uv run --locked python -X utf8 -m scripts.eval_expand

eval-ch06:
	uv run --locked python -X utf8 -m scripts.eval_ch06

eval-ch07:
	uv run --locked python -X utf8 -m scripts.eval_ch07

eval-ch05:
	uv run --locked python -X utf8 -m scripts.eval_ch05

mcp-up:
	uv run --locked python -X utf8 -m scripts.mcp_services up

mcp-down:
	uv run --locked python -X utf8 -m scripts.mcp_services down

eval-ch08:
	uv run --locked python -X utf8 -m scripts.eval_ch08

langfuse-up:
	docker compose -f docker-compose.langfuse.yml up -d

langfuse-down:
	docker compose -f docker-compose.langfuse.yml down

flywheel-schema:
	uv run --locked python -X utf8 -m scripts.kb_sql flywheel

flywheel:
	uv run --locked python -X utf8 -m scripts.flywheel_pipeline --limit $(or $(LIMIT),100)

flywheel-samples:
	uv run --locked python -X utf8 -m scripts.validate_flywheel_samples

calibrate-confidence:
	uv run --locked python -X utf8 -m scripts.calibrate_confidence

eval-flywheel:
	uv run --locked python -X utf8 -m scripts.eval_flywheel --triggered-by $(or $(TRIGGER),手动)

cost-report:
	uv run --locked python -X utf8 -m scripts.cost_by_intent --days $(or $(DAYS),7)
