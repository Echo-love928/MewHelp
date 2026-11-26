# MewHelp Ch01 纯对话客服

Python 3.12、FastAPI 和 LangChain。服务通过 OpenAI Chat Completions 协议直连上游，提供流式客服对话和结构化售后提取。

## 配置与启动

先安装 uv。在仓库根目录将 `.env.example` 复制为 `.env`。PowerShell 使用 `Copy-Item .env.example .env`，Bash 使用 `cp .env.example .env`。

| 配置 | 填写内容 |
| --- | --- |
| `CHAT_BASE_URL` | 上游的 OpenAI 兼容 API 地址，例如 `https://your-provider.example/v1`。填写 API 根路径即可。 |
| `CHAT_MODEL` | 上游识别的真实模型 ID。 |
| `CHAT_API_KEY` | 上游密钥，保存在已忽略的 `.env` 或环境变量中。 |
| `TOKEN_BUDGET` | 对话历史和本轮消息的近似 token 预算，默认 `2000`。系统提示词始终保留。 |

所选上游需要支持流式 Chat Completions 和 `response_format: json_schema`。同一组 `CHAT_*` 配置用于对话、提取和真实模型验收。

```sh
uv sync --locked
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

也可以用 `make dev` 或 `bash scripts/dev.sh` 启动。

## 聊天页面

服务启动后，在浏览器打开 [客服聊天页](http://127.0.0.1:8000/)。输入问题并发送，回复会随 SSE 流逐字显示。直接追问可沿用同一会话，点击「新对话」可清空页面并开始独立会话。`Enter` 发送，`Shift + Enter` 换行。

[接口文档](http://127.0.0.1:8000/docs)也可在同一服务中查看。

## 接口

`POST /api/chat` 接收 `session_id` 和 `message`。同一 `session_id` 可用于多轮对话，会话记录在进程重启后清空。每次请求保留本轮消息，并按预算从最近的完整轮次开始保留历史。本轮消息单独超出预算时返回 HTTP 422。流式响应使用 `data: {"delta": "…"}`，成功以 `data: [DONE]` 结束，上游失败以 `event: error` 结束。

`POST /api/extract` 接收 `text`，返回 `order_id`、`request_type` 和 `expected_solution`。订单号缺失时返回 `null`。诉求类型为退款、换货、维修、投诉或其他。上游失败或输出无法解析时返回 HTTP 502。

下面的 curl 示例可在 Bash 或 Git Bash 运行。

```sh
curl -sN http://127.0.0.1:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"s1","message":"你们卖猫粮吗？"}'
curl -fsS http://127.0.0.1:8000/api/extract -H 'Content-Type: application/json' \
  -d '{"text":"订单 MH20260701123 的猫爬架散架了，我要退款"}'
```

## 测试与验收

```sh
# 离线测试，也可用 make test
uv run --locked pytest -v

# 配置真实上游并启动服务后，从另一个终端运行
uv run --locked python -X utf8 scripts/eval_extract.py
uv run --locked python -X utf8 scripts/demo_chat.py
```

也可以用 `make eval` 运行提取评估，用 `bash scripts/demo_chat.sh` 运行两轮演示。提取评估期望 5/5 通过，并打印 `expected_solution` 供人工核对。两轮演示实时打印 SSE，检查第二轮能复述首轮提供的姓名和商品。两个脚本在检查失败时都会返回非零退出码。
