"""启动或停止本地物流与售后 MCP 服务。"""

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "log"
SERVICES = {"logistics": 8101, "aftersales": 8102}


def running(pid: int, module: str) -> bool:
    if os.name == "nt":
        command = [
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            f"(Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}').CommandLine",
        ]
    else:
        command = ["ps", "-o", "args=", "-p", str(pid)]
    result = subprocess.run(command, check=False, capture_output=True, text=True, errors="replace")
    return result.returncode == 0 and f"-m {module}" in result.stdout


def listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


def stop(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill.exe", "/PID", str(pid), "/T", "/F"], check=True, capture_output=True)
    else:
        subprocess.run(["kill", "-TERM", str(pid)], check=True)


def start(module: str, port: int, log_path: Path) -> int:
    if listening(port):
        raise RuntimeError(f"端口 {port} 已被使用，请检查该端口上的服务")
    detached = ({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt"
                else {"start_new_session": True})
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-m", module], cwd=ROOT,
            env={**os.environ, "PORT": str(port)}, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, **detached,
        )
    deadline = time.monotonic() + 15
    while process.poll() is None and time.monotonic() < deadline:
        if listening(port):
            return process.pid
        time.sleep(0.1)
    if process.poll() is None:
        stop(process.pid)
    raise RuntimeError(f"{module} 启动失败，请查看 {log_path}")


def main(action: str) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    for service, port in SERVICES.items():
        module = f"mcp_servers.{service}_server"
        pid_file = LOG_DIR / f"mcp-{service}.pid"
        value = pid_file.read_text(encoding="utf-8").strip() if pid_file.exists() else ""
        pid = int(value) if value.isdecimal() else None
        active = pid is not None and running(pid, module)
        if action == "down":
            if active:
                stop(pid)
            pid_file.unlink(missing_ok=True)
        elif not active:
            pid = start(module, port, LOG_DIR / f"mcp-{service}.log")
            pid_file.write_text(f"{pid}\n", encoding="utf-8")
            print(f"{service} MCP 已启动：http://127.0.0.1:{port}/mcp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("up", "down"))
    main(parser.parse_args().action)
