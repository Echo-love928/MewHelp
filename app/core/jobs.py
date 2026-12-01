import os
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from app.kb.sources import ROOT_DIR

LOG_DIR = ROOT_DIR / "log" / "acceptance"


@dataclass(frozen=True)
class JobSpec:
    label: str
    argv: tuple[str, ...]
    heavy: bool = False


JOBS = {
    "kb-preview": JobSpec("材料清单与切块预览", ("make", "kb-preview")),
    "kb-build": JobSpec("离线建库", ("make", "kb-build")),
    "seed-conv": JobSpec("灌入历史对话样例", ("make", "seed-conv")),
    "kb-mine": JobSpec("对话挖知识", ("make", "kb-mine"), heavy=True),
    "kb-vectorize": JobSpec("补齐待向量化知识", ("make", "kb-vectorize")),
    "kb-reset": JobSpec("清空知识库", ("make", "kb-reset"), heavy=True),
    "eval-rag": JobSpec("四策略 RAG 评估", (sys.executable, "-X", "utf8", "-m", "scripts.eval_ch04"), heavy=True),
    "cost-report": JobSpec("意图成本账", (sys.executable, "-X", "utf8", "-m", "scripts.cost_by_intent")),
    "flywheel": JobSpec("查重归并", (sys.executable, "-X", "utf8", "-m", "scripts.flywheel_pipeline")),
    "eval-flywheel": JobSpec("飞轮评估", (sys.executable, "-X", "utf8", "-m", "scripts.eval_flywheel"), heavy=True),
    "calibrate-confidence": JobSpec("置信度阈值校准", (sys.executable, "-X", "utf8", "-m", "scripts.calibrate_confidence"), heavy=True),
}


@dataclass
class Run:
    process: subprocess.Popen
    stopping: bool = False


class JobBusy(RuntimeError):
    pass


class JobUnavailable(RuntimeError):
    pass


_runs: dict[str, Run] = {}
_lock = Lock()


def _log_path(name: str) -> Path:
    return LOG_DIR / f"{name}.log"


def _tail(path: Path) -> list[str]:
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - 12000))
            return handle.read(12000).decode("utf-8", errors="replace").splitlines()[-80:]
    except FileNotFoundError:
        return []


def _status(name: str, include_log: bool = False) -> dict:
    spec = JOBS[name]
    run = _runs.get(name)
    code = run.process.poll() if run else None
    if run is None:
        state = "idle"
    elif code is None:
        state = "stopping" if run.stopping else "running"
    elif run.stopping:
        state = "stopped"
    else:
        state = "succeeded" if code == 0 else "failed"
    result = {
        "name": name, "label": spec.label, "heavy": spec.heavy,
        "available": shutil.which(spec.argv[0]) is not None,
        "state": state, "returncode": code,
    }
    if include_log:
        result["log"] = "\n".join(_tail(_log_path(name)))
    return result


def status(name: str) -> dict:
    with _lock:
        return _status(name, include_log=True)


def list_jobs() -> list[dict]:
    with _lock:
        return [_status(name) for name in JOBS]


def start(name: str) -> dict:
    spec = JOBS[name]
    with _lock:
        current = _runs.get(name)
        if current and current.process.poll() is None:
            raise JobBusy("该作业仍在运行")
        executable = shutil.which(spec.argv[0])
        if executable is None:
            raise JobUnavailable("启动应用的环境中找不到该作业所需的程序")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        try:
            with _log_path(name).open("wb") as output:
                process = subprocess.Popen(
                    [executable, *spec.argv[1:]], cwd=ROOT_DIR,
                    stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                    env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"},
                    **options,
                )
        except OSError as exc:
            raise JobUnavailable("无法启动作业，请检查运行环境与日志目录") from exc
        _runs[name] = Run(process)
        return _status(name, include_log=True)


def stop(name: str) -> dict:
    JOBS[name]
    with _lock:
        run = _runs.get(name)
        if run and not run.stopping and run.process.poll() is None:
            try:
                if os.name == "nt":
                    terminator = subprocess.run(
                        ["taskkill.exe", "/PID", str(run.process.pid), "/T", "/F"],
                        capture_output=True, check=False, timeout=5,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                    if terminator.returncode and run.process.poll() is None:
                        raise JobUnavailable("停止作业失败")
                else:
                    os.killpg(run.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            run.stopping = True
        return _status(name, include_log=True)
