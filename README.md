# MewHelp 电商客服

Python 3.12、FastAPI、LangGraph、LangChain、MySQL 和 Milvus Standalone。LangGraph 先补全会话中的指代，再把九类意图分到政策和商品检索、业务 Agent、投诉、固定话术和退款流程五个出口。客服 Agent 使用内置工具和两台 MCP 服务，订单、商品、物流和售后查询使用可复现的模拟数据。政策和公开型号规格由 BGE-M3 和中文 BM25 混合召回，再使用 BGE Reranker 重排。

## 配置与启动

先安装 uv。在仓库根目录将 `.env.example` 复制为 `.env`。PowerShell 使用 `Copy-Item .env.example .env`，Bash 使用 `cp .env.example .env`。

| 配置 | 填写内容 |
| --- | --- |
| `CHAT_BASE_URL` | 上游的 OpenAI 兼容 API 地址，例如 `https://your-provider.example/v1`。填写 API 根路径即可。 |
| `CHAT_MODEL` | 上游识别的模型 ID。Ch02 设计指定 `glm-5.2`。 |
| `INTENT_MODEL` | 意图识别模型，留空时沿用 `CHAT_MODEL`。小模型和升级阈值的配置为后续成本模式预留。 |
| `CHAT_API_KEY` | 上游密钥，保存在已忽略的 `.env` 或环境变量中。 |
| `TOKEN_BUDGET` | 对话历史和本轮消息的近似 token 预算，默认 `2000`。系统提示词始终保留。 |
| `MAX_AGENT_STEPS` | 单轮 ReAct 最多调用模型的次数，默认 `6`。 |
| `CHECKPOINTER_DB_PATH` | 会话 checkpoint 文件，默认 `data/ch05_checkpoints.sqlite`。 |
| `DATABASE_URL` | 应用库连接串，默认 `mysql+asyncmy://root:root@localhost:3306/mewhelp`。 |
| `TEST_DATABASE_URL` | 集成测试库连接串，默认 `mysql+asyncmy://root:root@localhost:3306/mewhelp_test`。 |

所选上游需要支持 Chat Completions 工具调用、流式输出、意图分类使用的 JSON 模式和售后提取使用的 `response_format: json_schema`。启动 Docker 后在项目根目录运行以下命令。

```sh
docker compose up -d --wait
uv sync --locked
uv run --locked python -X utf8 -m scripts.mcp_services up
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

MySQL 首次创建数据卷时会运行 `sql/` 下的建表与种子脚本。已有开发库应用 `sql/ch08-ddl.sql` 后，运行 `make flywheel-schema` 升级第 9 章表结构。默认端口不可用时，可在启动 Compose 前设置 `MYSQL_PORT` 并同步调整两个数据库连接串。也可以用 `make dev` 或 `bash scripts/dev.sh` 一并启动 MCP 服务和客服应用。

审计表迁移、工具扩展和工单验收步骤见[第 8 章运行与验收](dev-notes/ch08.md)。

## 知识库与 RAG 评估

在 `.env` 配置 `EMBED_API_KEY` 或 `SILICONFLOW_API_KEY`。默认的硅基流动重排和 GLM‑5.2 同样可使用这组密钥。自定义上游时分别设置 `RERANK_*` 与 `RAG_CHAT_*`。Milvus Standalone 默认监听 `http://localhost:19530`，已有 `KB_MILVUS_URI` 指向 Lite 文件的配置需要更新。

复用 MySQL 数据卷时，先运行 `make kb-init rag-init` 更新表结构。`make kb-build` 导入四份材料并原地更新对应的 ch03 来源块。`make kb-vectorize` 会把已有 MySQL 知识块按原 ID 补入新集合。向量化中途失败后可继续执行同一命令。

终端可运行同一套建库与验证命令。

```sh
make smoke-embed
make smoke-rag
make kb-preview
make kb-build
make kb-vectorize
make eval-check
make eval-rag
make judge-check
```

没有 GNU Make 时，可以用 `uv run --locked python -X utf8 -m scripts.kb_sql schema` 和 `uv run --locked python -X utf8 -m scripts.kb_sql rag` 建表，再依次用模块 `scripts.build_kb`、`scripts.vectorize_kb`、`scripts.validate_eval_ch04` 和 `scripts.eval_ch04` 执行对应步骤。

从 `/admin` 进入 `/kb` 可以预览材料、检索和维护知识块。`/rag-eval` 可查看四策略报告、处置编造个案和重跑评估。报告位于 `data/ch04/reports/rag_eval.json` 和 `rag_eval.txt`。裁判回归使用已有的人工处置和当时的证据快照。

## 聊天页面

服务启动后，在浏览器打开客服聊天页。工具调用会在气泡里显示徽章，查询期间显示等待动画，最终答复以 SSE 发送。浏览器保存会话 ID，刷新后可继续追问，点击「新对话」开始独立会话。`Enter` 发送，`Shift + Enter` 换行。 [打开客服聊天页](http://127.0.0.1:8000/)

投诉会显示「转人工」和「建工单」。转人工在浏览器里模拟。建工单时填写反馈类别和描述，提交后显示工单号。也可以直接继续对话。

在对话中明确请求建工单时，小喵会先核对问题，再展示工单类型和描述。点击「确认提交」后会收到工单号，点击「取消」则结束本次建单。

退款或售后咨询缺订单号时，聊天会显示订单卡片。点选后在同一轮继续查订单和政策。符合申请条件时可打开「提交退款工单」，选择退款原因并提交。页面会显示工单号。

[接口文档](http://127.0.0.1:8000/docs)也可在同一服务中查看。

## 接口

`POST /api/chat` 接收 `user_id`、`message` 和可选的 `conversation_id`。省略会话 ID 会创建新会话。续接时发送同一 `user_id` 和上次返回的会话 ID。本轮消息单独超出 token 预算时返回 HTTP 422。

流式响应发送工具事件 `{"event":"tool","name":"query_logistics"}`、可选的引用事件 `{"event":"citations","items":[…]}`、回答 `{"delta":"…"}`、可选的动作事件 `{"event":"actions","items":[…]}` 和会话事件 `{"event":"done","conversation_id":1}`，最后发送 `data: [DONE]`。发生错误时通过 `event: error` 返回说明。

`POST /api/agent` 接收相同请求体，一次返回 `conversation_id`、`answer`、`tool_calls`、`tool_results`、`suggested_actions` 和 `interrupt`。待选订单时，`interrupt` 是订单列表。待确认工单时，`interrupt` 包含 `type="confirm_ticket"`、`preview` 和 `interrupt_id`。其余情况下为 `null`。工具出错会在对应结果中标记 `ok: false`。会话不存在、上游不可用和数据库不可用分别返回 HTTP 404、502 和 503。

流式聊天待选订单时会发送 `event: interrupt`，载荷含 `kind="select_order"`、`orders` 和 `conversation_id`。向 `POST /api/actions/resume` 提交同一 `conversation_id` 和所选 `order_id` 可续跑，响应沿用聊天 SSE 格式。

待确认工单时，同一事件携带 `kind="confirm_ticket"`、`preview`、`interrupt_id` 和 `conversation_id`。客户端向同一续跑接口提交 `conversation_id`、工单的 `interrupt_id` 和布尔值 `confirmed`，确认和取消都返回 SSE。

`POST /api/actions/create-ticket` 接收 `conversation_id`、`ticket_type` 和 `description`，返回 `ticket_no` 和 `status`。反馈类别为售后、投诉或咨询，工单创建时为待处理。

`POST /api/actions/create-refund` 接收 `conversation_id`、`order_id` 和 `reason`，返回 `ticket_no` 和 `status`。退款原因可选七天无理由、质量问题、发错货、不想要了、其他。浏览器在续跑和提交退款请求中也会发送 `user_id` 供校验。

`POST /api/extract` 接收 `text`，返回 `order_id`、`request_type` 和 `expected_solution`。订单号缺失时返回 `null`。诉求类型为退款、换货、维修、投诉或其他。上游失败或输出无法解析时返回 HTTP 502。

下面的 curl 示例可在 Bash 或 Git Bash 运行。

```sh
curl -sN http://127.0.0.1:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"user_id":"u1","message":"订单 1001 的物流到哪了"}'
curl -fsS http://127.0.0.1:8000/api/agent -H 'Content-Type: application/json' \
  -d '{"user_id":"u1","message":"电子发票一般多久能开出来？"}'
curl -fsS http://127.0.0.1:8000/api/extract -H 'Content-Type: application/json' \
  -d '{"text":"订单 MH20260701123 的猫爬架散架了，我要退款"}'
```

## 测试与验收

```sh
# 单测与 MySQL 集成测试，也可用 make test
uv run --locked pytest -v

# 仅执行离线测试
uv run --locked pytest -m 'not mysql and not milvus'

# 配置真实上游并启动服务后，从另一个终端运行
uv run --locked python -X utf8 scripts/smoke_toolcall.py
uv run --locked python -X utf8 scripts/eval_agent.py
uv run --locked python -X utf8 scripts/eval_extract.py
uv run --locked python -X utf8 scripts/demo_chat.py
```

`make eval-agent` 验证非流式接口，`bash scripts/demo_agent.sh` 显示三条样例的 JSON 响应。第 5 章提供以下验证命令。

```sh
make smoke-langgraph
make demo-ch05
make eval-intent
make eval-ch05
```

`make eval-ch05` 使用真实服务、MySQL 与 SQLite checkpoint。若服务使用自定义端口或 checkpoint 路径，可运行 `uv run --locked python -X utf8 -m scripts.eval_ch05 --base-url http://127.0.0.1:8000 --checkpoint-db data/ch05_checkpoints.sqlite` 并替换对应值。验收会创建一条标记为第 5 章验收的工单。

1. 「电子发票一般多久能开出来？」返回可点击的引用，检查点包含 `route=knowledge` 和 `forced_rag=True`。
2. 「订单 1001 的物流到哪了」先显示 `query_order`，再显示使用快递单号的 `query_logistics`。
3. 「我要投诉」显示两个独立操作。转人工显示转接通知和问候。点建工单会打开空白表单，确认提交后才显示工单号。
4. 「你好呀」返回固定的闲聊话术。
5. 「我手机尾号 1001 那个订单发货没？现在到哪了？」用订单工具的 `tracking_no` 继续查物流，日志显示 Agent 步数大于 1。

### Ch06 意图分流与退款验收

复用开发库数据卷时，先执行以下命令给工单类型增加「退款」。新建数据卷会自动应用同一 SQL 文件。

```sh
docker compose exec -T mysql mysql -uroot -proot --default-character-set=utf8mb4 mewhelp -e 'source /docker-entrypoint-initdb.d/ch06-ticket-type.sql'
```

```sh
make smoke-interrupt
make eval-coref
make eval-expand
make eval-intent
make eval-ch06
```

`make eval-ch06` 需要运行中的应用、配置好的模型上游和已导入政策的 Milvus。使用自定义端口或检查点时，通过 `uv run --locked python -X utf8 -m scripts.eval_ch06 --base-url ... --checkpoint-db ...` 指定。会话日志中的 `coref`、`resolved_query`、`route` 和 `retrieve_policy` 对应改写、路由和证据检索。

### Ch07 会话上下文管理

新建 MySQL 数据卷会自动安装会话字段与摘要表。复用上一章的开发库时，按顺序执行一次迁移。

```sh
docker compose exec -T mysql mysql -uroot -proot --default-character-set=utf8mb4 mewhelp -e 'source /docker-entrypoint-initdb.d/ch07-ddl.sql'
docker compose exec -T mysql mysql -uroot -proot --default-character-set=utf8mb4 mewhelp -e 'source /docker-entrypoint-initdb.d/ch07-layers.sql'
make eval-ch07
```

用 `docker compose port mysql 3306` 查看宿主机映射端口，启动应用和运行测试时为 `DATABASE_URL`、`TEST_DATABASE_URL` 使用该端口。

在网页打开多个会话，切换并核对历史原文。手动长对话验收时，可先用默认配置，再临时设置 `CONTEXT_WINDOW_MAX_TOKENS=1800` 重启服务，观察长对话的分层和摘要。先提到一个订单号，继续交流 20 轮以上，再问「最开始那个订单后来怎么说」。在 `log/app.log` 查看 `model_ctx`、`history_ctx`、`层1 降级`、`summary trigger` 和 `summary done`。

会话历史接口 `GET /api/conversations/{id}/messages?user_id=...` 使用聊天页面的用户标识校验会话归属。

## 第 9 章 · 可观测性与数据飞轮

`make langfuse-up` 启动独立的 Langfuse v3、Postgres、ClickHouse、Redis 和 MinIO。在 `http://localhost:3000` 建立组织与项目，把项目公钥、私钥和 `LANGFUSE_BASE_URL=http://localhost:3000` 写入 `.env`，然后重启客服应用。三项齐全时，对话按 `conversation_id` 归入 Langfuse 会话。`make langfuse-down` 停止独立服务并保留数据卷。Compose 自带本机开发凭据，部署时通过 Compose 环境变量设置独立凭据与加密密钥。

聊天页的「没有帮助」、检索置信度不足及模型自评不足会进入同一问题池。从 `/admin` 进入「飞轮待审」，可查看待归并计数、启动查重归并并查看原话和召回片段。命令行也可运行 `make flywheel`。审核通过前，先核对垃圾过滤、时效与频次，再确认或编辑预填的 AI 建议答案。通过后答案同步写入 MySQL 并建立 Milvus 向量。已有审核决定的同义问题会累计出现次数。

在 `/observability` 查看和重跑报表，也可用以下命令。两份 JSON 与终端报告写在 `data/ch09/reports/`，评估趋势由 `eval_runs` 提供。校准脚本用第 4 章 A/B/C/D 桶比较可答通过率与应拒放行率。更新知识库或模型后，按最新的推荐值回填 `app/config.py` 并重启服务，或设置 `EVIDENCE_CONFIDENCE_THRESHOLD`。

```bash
make cost-report DAYS=7
make calibrate-confidence
make eval-flywheel
make flywheel-samples
```

没有 GNU Make 时，可用 `docker compose -f docker-compose.langfuse.yml up -d`，并用 `uv run --locked python -X utf8 -m` 运行 `scripts.kb_sql flywheel`、`scripts.flywheel_pipeline`、`scripts.cost_by_intent --days 7`、`scripts.calibrate_confidence`、`scripts.eval_flywheel` 和 `scripts.validate_flywheel_samples`。

如果已有第 4 章真实检索快照，可给 `scripts.eval_flywheel` 加 `--checkpoint data/ch04/reports/.retrieval_checkpoint.json`，用固定证据重新做生成和忠实度裁判。趋势会注明证据与模型来源，并标记快照中缺失的题目。

定时运行示例。将目录换成实际项目路径，并让 cron 能找到 `uv`。

```cron
*/30 * * * * cd /srv/mewhelp && make flywheel
0 3 * * * cd /srv/mewhelp && make eval-flywheel TRIGGER=定时
```
