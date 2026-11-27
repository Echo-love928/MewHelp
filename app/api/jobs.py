from fastapi import APIRouter, HTTPException, Request

from app.core import jobs

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


def verify_write_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if request.headers.get("sec-fetch-site") == "cross-site" or (
        origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}"
    ):
        raise HTTPException(403, "该操作只接受同源请求")


@router.get("")
def all_jobs():
    return jobs.list_jobs()


@router.get("/{name}")
def job_status(name: str):
    if name not in jobs.JOBS:
        raise HTTPException(404, "未知作业")
    return jobs.status(name)


@router.post("/{name}", status_code=202)
def start_job(name: str, request: Request):
    if name not in jobs.JOBS:
        raise HTTPException(404, "未知作业")
    verify_write_origin(request)
    try:
        return jobs.start(name)
    except jobs.JobBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except jobs.JobUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post("/{name}/stop")
def stop_job(name: str, request: Request):
    if name not in jobs.JOBS:
        raise HTTPException(404, "未知作业")
    verify_write_origin(request)
    try:
        return jobs.stop(name)
    except jobs.JobUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
