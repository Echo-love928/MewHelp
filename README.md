# MewHelp 电商客服

Python 3.12、FastAPI、LangChain、MySQL 和 Milvus Lite。客服通过 Function Calling 查询订单、商品、物流和政策，或登记人工工单。订单、商品和物流工具使用可复现的模拟数据。知识原文、工单与会话消息保存到 MySQL，政策问答使用 BGE-M3 向量检索。

## 配置与启动

先安装 uv。在仓库根目录将 `.env.example` 复制为 `.env`。PowerShell 使用 `Copy-Item .env.example .env`，Bash 使用 `cp .env.example .env`。

| 配置 | 填写内容 |
| --- | --- |
| `CHAT_BASE_URL` | 上游的 OpenAI 兼容 API 地址，例如 `https://your-provider.example/v1`。填写 API 根路径即可。 |
| `CHAT_MODEL` | 上游识别的模型 ID。Ch02 设计指定 `glm-5.2`。 |
| `CHAT_API_KEY` | 上游密钥，保存在已忽略的 `.env` 或环境变量中。 |
| `TOKEN_BUDGET` | 对话历史和本轮消息的近似 token 预算，默认 `2000`。系统提示词始终保留。 |
| `DATABASE_URL` | 应用库连接串，默认 `mysql+asyncmy://root:root@localhost:3306/mewhelp`。 |
| `TEST_DATABASE_URL` | 集成测试库连接串，默认 `mysql+asyncmy://root:root@localhost:3306/mewhelp_test`。 |

所选上游需要支持 Chat Completions 工具调用、流式输出和售后提取使用的 `response_format: json_schema`。启动 Docker 后在项目根目录运行以下命令。

```sh
docker compose up -d --wait
uv sync --locked
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

MySQL 首次创建数据卷时会运行 `sql/` 下的建表与种子脚本。默认端口不可用时，可在启动 Compose 前设置 `MYSQL_PORT` 并同步调整两个数据库连接串。也可以用 `make dev` 或 `bash scripts/dev.sh` 启动应用。

## Ch03 知识库

在 `.env` 配置 `EMBED_API_KEY`（也接受 `SILICONFLOW_API_KEY`）。嵌入默认使用硅基流动的 `BAAI/bge-m3`，Milvus Lite 数据默认保存在 `data/milvus_knowledge.db`。复用已有 MySQL 数据卷时先执行 `make kb-init` 创建 ch03 两张表。无 GNU Make 的环境可直接运行 `uv run --locked python -X utf8 -m scripts.kb_sql schema`。后台作业按钮使用启动应用时 PATH 中的 GNU Make 和 uv。

启动应用后打开 `/admin`，进入 `/kb` 查看材料、预览切块和录入 Markdown。「离线建库」将三份材料写入 MySQL，「向量化待补块」将 pending 补进 Milvus。向量化中途失败后按同一个按钮即可继续。对话挖知识区可以导入合成历史会话，运行批量抽取并查看暂存记录。

终端可运行同一套建库与验证命令。

```sh
make smoke-embed
make kb-preview
make kb-build
make kb-vectorize
make eval-retrieval
make eval-mining
```

查询路线为 dense 向量单路。可选配置 `EMBED_BASE_URL`、`EMBED_MODEL`、`KB_MILVUS_URI`、`RETRIEVAL_TOP_K`（默认 3）、`RETRIEVAL_MIN_SCORE`（默认 0.4）见 `.env.example`。开发服务按默认设置监听本机回环地址。

## 聊天页面

服务启动后，在浏览器打开客服聊天页。工具调用会在气泡里显示徽章，查询期间显示等待动画，有工具时最终回复逐段显示。直答以一帧返回。浏览器保存会话 ID，刷新后可继续追问，点击「新对话」开始独立会话。`Enter` 发送，`Shift + Enter` 换行。 [打开客服聊天页](http://127.0.0.1:8000/)

[接口文档](http://127.0.0.1:8000/docs)也可在同一服务中查看。

## 接口

`POST /api/chat` 接收 `user_id`、`message` 和可选的 `conversation_id`。省略会话 ID 会创建新会话。续接时发送同一 `user_id` 和上次返回的会话 ID。本轮消息单独超出 token 预算时返回 HTTP 422。

流式响应依次发送工具事件 `{"event":"tool","name":"query_logistics"}`、回答 `{"delta":"…"}` 和会话事件 `{"event":"done","conversation_id":1}`，最后发送 `data: [DONE]`。发生错误时通过 `event: error` 返回说明。

`POST /api/agent` 接收相同请求体，一次返回 `conversation_id`、`answer`、`tool_calls` 和 `tool_results`。工具出错会在对应结果中标记 `ok: false`。会话不存在、上游不可用和数据库不可用分别返回 HTTP 404、502 和 503。

`POST /api/extract` 接收 `text`，返回 `order_id`、`request_type` 和 `expected_solution`。订单号缺失时返回 `null`。诉求类型为退款、换货、维修、投诉或其他。上游失败或输出无法解析时返回 HTTP 502。

下面的 curl 示例可在 Bash 或 Git Bash 运行。

```sh
curl -sN http://127.0.0.1:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"user_id":"u1","message":"订单 1001 的物流到哪了"}'
curl -fsS http://127.0.0.1:8000/api/agent -H 'Content-Type: application/json' \
  -d '{"user_id":"u1","message":"退货政策是什么"}'
curl -fsS http://127.0.0.1:8000/api/extract -H 'Content-Type: application/json' \
  -d '{"text":"订单 MH20260701123 的猫爬架散架了，我要退款"}'
```

## 测试与验收

```sh
# 单测与 MySQL 集成测试，也可用 make test
uv run --locked pytest -v

# 没有运行 MySQL 时，仅执行离线测试
uv run --locked pytest -m 'not mysql'

# 配置真实上游并启动服务后，从另一个终端运行
uv run --locked python -X utf8 scripts/smoke_toolcall.py
uv run --locked python -X utf8 scripts/eval_agent.py
uv run --locked python -X utf8 scripts/eval_extract.py
uv run --locked python -X utf8 scripts/demo_chat.py
```

`make eval-agent` 运行工具选择评估，`bash scripts/demo_agent.sh` 显示三条验收问题的 JSON 轨迹。也可以在聊天页逐条验收。

1. 「订单 1001 的物流到哪了」显示 `query_logistics` 徽章并根据工具结果作答。
2. 「退货政策是什么」显示 `query_faq` 徽章，列出退货期限、商品要求和具体规则，并给出温馨提示。
3. 「邮费是多少」触发 `query_faq`，召回「运费怎么算」，回复满 99 元包邮、未满收取 10 元及偏远地区另计。在 `/kb` 可同时查看这条问法的召回分数与知识块。
