import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.types import Scope

from app.api.acceptance import router as acceptance_router
from app.api.actions import router as actions_router
from app.api.agent import router as agent_router
from app.api.admin import router as admin_router
from app.api.chat import router as chat_router
from app.api.conversations import router as conversations_router
from app.api.extract import router as extract_router
from app.api.feedback import router as feedback_router
from app.api.jobs import router as jobs_router
from app.api.kb import router as kb_router
from app.api.observability import router as observability_router
from app.api.rageval import router as rageval_router
from app.api.review import router as review_router
from app.api.topics import router as topics_router
from app.graph.runtime import graph_lifespan
from app.tools.registry import builtin_specs


class RevalidatingStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


@asynccontextmanager
async def lifespan(_: FastAPI):
    builtin_specs()
    directory = Path("log")
    directory.mkdir(exist_ok=True)
    logger = logging.getLogger("uvicorn.error.ch07")
    previous_level = logger.level
    handler = logging.FileHandler(directory / "app.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        async with graph_lifespan():
            yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        handler.close()


app = FastAPI(title="MewHelp", version="0.1.0", lifespan=lifespan)
app.include_router(chat_router)
app.include_router(conversations_router)
app.include_router(agent_router)
app.include_router(actions_router)
app.include_router(extract_router)
app.include_router(admin_router)
app.include_router(jobs_router)
app.include_router(kb_router)
app.include_router(rageval_router)
app.include_router(feedback_router)
app.include_router(review_router)
app.include_router(observability_router)
app.include_router(topics_router)
app.include_router(acceptance_router)

web = Path(__file__).resolve().parent / "web"
app.mount("/static", RevalidatingStaticFiles(directory=web / "static"), name="static")


@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    return FileResponse(web / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/kb", include_in_schema=False)
def kb_page() -> FileResponse:
    return FileResponse(web / "kb.html", headers={"Cache-Control": "no-cache"})


@app.get("/admin", include_in_schema=False)
def admin_page() -> FileResponse:
    return FileResponse(web / "admin.html", headers={"Cache-Control": "no-cache"})


@app.get("/rag-eval", include_in_schema=False)
def rag_eval_page() -> FileResponse:
    return FileResponse(web / "rageval.html", headers={"Cache-Control": "no-cache"})


@app.get("/review", include_in_schema=False)
def review_page() -> FileResponse:
    return FileResponse(web / "review.html", headers={"Cache-Control": "no-cache"})


@app.get("/observability", include_in_schema=False)
def observability_page() -> FileResponse:
    return FileResponse(web / "observability.html", headers={"Cache-Control": "no-cache"})


@app.get("/topics", include_in_schema=False)
def topics_page() -> FileResponse:
    return FileResponse(web / "topics.html", headers={"Cache-Control": "no-cache"})


@app.get("/topics/questions", include_in_schema=False)
def topic_questions_page() -> FileResponse:
    return FileResponse(web / "topic-questions.html", headers={"Cache-Control": "no-cache"})


@app.get("/acceptance", include_in_schema=False)
def acceptance_page() -> FileResponse:
    return FileResponse(web / "acceptance.html", headers={"Cache-Control": "no-cache"})


@app.get("/acceptance/eval", include_in_schema=False)
def acceptance_eval_page() -> FileResponse:
    return FileResponse(web / "acceptance-eval.html", headers={"Cache-Control": "no-cache"})


@app.get("/acceptance/data", include_in_schema=False)
def acceptance_data_page() -> FileResponse:
    return FileResponse(web / "acceptance-data.html", headers={"Cache-Control": "no-cache"})


@app.get("/acceptance/errors", include_in_schema=False)
def acceptance_errors_page() -> FileResponse:
    return FileResponse(web / "acceptance-errors.html", headers={"Cache-Control": "no-cache"})
