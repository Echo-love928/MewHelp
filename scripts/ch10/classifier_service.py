"""Start or stop the local classifier using the repository's process helpers."""

import argparse

import httpx
from filelock import FileLock

from app.core.topic_artifacts import CLASSIFIER_URL, ONNX, read_json
from scripts.mcp_services import LOG_DIR, running, start, stop

MODULE = "scripts.ch10.serve"
PORT = 8110
PID_FILE = LOG_DIR / "classifier.pid"
LOG_FILE = LOG_DIR / "classifier.log"


def main(action: str) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    with FileLock(LOG_DIR / ".classifier.lock", timeout=0):
        raw = PID_FILE.read_text(encoding="utf-8").strip() if PID_FILE.exists() else ""
        pid = int(raw) if raw.isdecimal() else None
        active = pid is not None and running(pid, MODULE)
        if action == "down":
            if active:
                stop(pid)
            PID_FILE.unlink(missing_ok=True)
            print("分类器已停止")
            return
        config = read_json(ONNX / "threshold.json")
        if active:
            with httpx.Client(base_url=CLASSIFIER_URL, timeout=2, trust_env=False) as client:
                response = client.get("/healthz")
                response.raise_for_status()
            if response.json().get("model_id") != config["model_id"]:
                stop(pid)
                PID_FILE.unlink(missing_ok=True)
                active = False
        if not active:
            pid = start(MODULE, PORT, LOG_FILE)
            PID_FILE.write_text(f"{pid}\n", encoding="utf-8")
        print(f"分类器已启动：{CLASSIFIER_URL}（PID {pid}）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("up", "down"))
    main(parser.parse_args().action)
