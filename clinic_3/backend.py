"""Flask control service for a clinic Flower client.

The same file can be copied to clinic_1, clinic_2, and clinic_3. The clinic ID,
backend port, data paths, and Flower server address are discovered from the
folder name or environment variables.
"""

from __future__ import annotations

from collections import Counter, deque
from pathlib import Path
from typing import Any
import json
import os
import re
import subprocess as sp
import sys
import threading
import time
import urllib.error
import urllib.request

import pandas as pd
from flask import Flask, jsonify

APP_DIR = Path(__file__).resolve().parent


def _normalise_clinic_id(value: str) -> str:
    return value.strip().lower().replace(" ", "_")


CLINIC_ID = _normalise_clinic_id(os.getenv("CLINIC_ID", APP_DIR.name))
_match = re.search(r"(\d+)$", CLINIC_ID)
CLINIC_NUMBER = int(_match.group(1)) if _match else 1

CLIENT_SCRIPT = Path(
    os.getenv("FLOWER_CLIENT_SCRIPT", str(APP_DIR / "client.py"))
).expanduser().resolve()
METADATA_PATH = Path(
    os.getenv("CLINIC_METADATA_PATH", str(APP_DIR / "metadata.csv"))
).expanduser().resolve()
DATA_DIR = Path(
    os.getenv("CLINIC_DATA_DIR", str(APP_DIR / "data"))
).expanduser().resolve()
CENTRAL_SERVER_HOST = os.getenv("CENTRAL_SERVER_HOST", "127.0.0.1").strip()
FLOWER_SERVER_PORT = int(os.getenv("FLOWER_SERVER_PORT", "8080"))
CENTRAL_BACKEND_PORT = int(os.getenv("CENTRAL_BACKEND_PORT", "5000"))
FLOWER_SERVER_ADDRESS = os.getenv(
    "FLOWER_SERVER_ADDRESS",
    f"{CENTRAL_SERVER_HOST}:{FLOWER_SERVER_PORT}",
).strip()
CENTRAL_BACKEND_URL = os.getenv(
    "CENTRAL_BACKEND_URL",
    f"http://{CENTRAL_SERVER_HOST}:{CENTRAL_BACKEND_PORT}",
).rstrip("/")

# Bind Flask on all interfaces for container compatibility. The local Streamlit
# process still talks to it through 127.0.0.1 by default.
BACKEND_HOST = os.getenv("CLINIC_BACKEND_HOST", "0.0.0.0").strip()
BACKEND_PORT = int(os.getenv("CLINIC_BACKEND_PORT", str(5000 + CLINIC_NUMBER)))
BACKEND_PUBLIC_URL = os.getenv(
    "CLINIC_BACKEND_PUBLIC_URL",
    os.getenv("CLINIC_BACKEND_URL", f"http://127.0.0.1:{BACKEND_PORT}"),
).rstrip("/")
LOG_MAX_LINES = max(100, int(os.getenv("FL_LOG_MAX_LINES", "3000")))
HEARTBEAT_SECONDS = max(1.0, float(os.getenv("CLIENT_HEARTBEAT_SECONDS", "2")))

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__)

_state_lock = threading.RLock()
_logs: deque[str] = deque(maxlen=LOG_MAX_LINES)
_process: sp.Popen[str] | None = None
_reader_thread: threading.Thread | None = None
_heartbeat_thread: threading.Thread | None = None
_heartbeat_stop = threading.Event()


def _append_log(message: str) -> None:
    text = str(message).rstrip("\r\n")
    if not text:
        return
    with _state_lock:
        _logs.append(text)
    print(text, flush=True)


def _process_is_running_unlocked() -> bool:
    return _process is not None and _process.poll() is None


def _process_is_running() -> bool:
    with _state_lock:
        return _process_is_running_unlocked()


def _post_central(endpoint: str, payload: dict[str, Any]) -> None:
    url = f"{CENTRAL_BACKEND_URL}{endpoint}"
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=1.5):
            pass
    except (urllib.error.URLError, TimeoutError, OSError):
        # The client must still work even if the central dashboard backend is off.
        pass


def _heartbeat_payload(status: str | None = None) -> dict[str, Any]:
    with _state_lock:
        proc = _process
        running = _process_is_running_unlocked()
        pid = proc.pid if running and proc is not None else None
    return {
        "clinic_id": CLINIC_ID,
        "running": running,
        "status": status or ("running" if running else "stopped"),
        "backend_url": BACKEND_PUBLIC_URL,
        "server_address": FLOWER_SERVER_ADDRESS,
        "pid": pid,
    }


def _heartbeat_loop() -> None:
    _post_central("/register_client", _heartbeat_payload("starting"))
    while not _heartbeat_stop.wait(HEARTBEAT_SECONDS):
        _post_central("/client_heartbeat", _heartbeat_payload())
    _post_central("/unregister_client", _heartbeat_payload("stopped"))


def _ensure_heartbeat_thread() -> None:
    global _heartbeat_thread
    with _state_lock:
        if _heartbeat_thread is not None and _heartbeat_thread.is_alive():
            return
        _heartbeat_stop.clear()
        _heartbeat_thread = threading.Thread(
            target=_heartbeat_loop,
            daemon=True,
            name=f"{CLINIC_ID}-heartbeat",
        )
        _heartbeat_thread.start()


def _capture_logs(proc: sp.Popen[str]) -> None:
    global _process

    stdout = proc.stdout
    if stdout is not None:
        for line in iter(stdout.readline, ""):
            if not line:
                break
            _append_log(line)

    return_code = proc.wait()
    _append_log(f"[backend] Flower client process exited with code {return_code}.")
    with _state_lock:
        if _process is proc:
            _process = None
    _post_central("/unregister_client", _heartbeat_payload(f"exited ({return_code})"))


def _terminate_process(proc: sp.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            sp.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                check=False,
                stdout=sp.DEVNULL,
                stderr=sp.DEVNULL,
            )
        else:
            proc.terminate()
            proc.wait(timeout=5)
    except (OSError, sp.TimeoutExpired):
        try:
            proc.kill()
        except OSError:
            pass


def _find_image_files() -> list[Path]:
    if not DATA_DIR.is_dir():
        return []
    return [
        path
        for path in DATA_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    ]


def _dataset_summary() -> dict[str, Any]:
    summary: dict[str, Any] = {
        "clinic_id": CLINIC_ID,
        "metadata_path": str(METADATA_PATH),
        "data_dir": str(DATA_DIR),
        "metadata_exists": METADATA_PATH.is_file(),
        "data_dir_exists": DATA_DIR.is_dir(),
        "rows": 0,
        "image_files": 0,
        "matched_images": 0,
        "missing_images": 0,
        "classes": 0,
        "class_distribution": {},
        "file_extensions": {},
        "columns": [],
        "preview": [],
        "errors": [],
    }

    image_files = _find_image_files()
    summary["image_files"] = len(image_files)
    summary["file_extensions"] = dict(
        sorted(Counter(path.suffix.lower() for path in image_files).items())
    )
    available_names = {path.name.lower() for path in image_files}
    available_stems = {path.stem.lower() for path in image_files}

    if not METADATA_PATH.is_file():
        summary["errors"].append(f"Metadata file not found: {METADATA_PATH}")
        return summary
    if not DATA_DIR.is_dir():
        summary["errors"].append(f"Data directory not found: {DATA_DIR}")

    try:
        dataframe = pd.read_csv(METADATA_PATH)
    except Exception as exc:  # pandas parser errors should be returned to UI
        summary["errors"].append(f"Unable to read metadata: {exc}")
        return summary

    summary["rows"] = int(len(dataframe))
    summary["columns"] = [str(column) for column in dataframe.columns]
    summary["preview"] = dataframe.head(10).fillna("").astype(str).to_dict("records")

    if "dx" in dataframe.columns:
        labels = dataframe["dx"].astype(str).str.strip().str.lower()
        distribution = labels.value_counts(dropna=False).sort_index()
        summary["class_distribution"] = {
            str(label): int(count) for label, count in distribution.items()
        }
        summary["classes"] = int(distribution.size)
    else:
        summary["errors"].append("metadata.csv does not contain a 'dx' column")

    if "image_id" in dataframe.columns and image_files:
        matched = 0
        for value in dataframe["image_id"].astype(str).str.strip():
            lower = value.lower()
            candidate_name = lower if Path(lower).suffix else f"{lower}.jpg"
            if candidate_name in available_names or Path(lower).stem in available_stems:
                matched += 1
        summary["matched_images"] = matched
        summary["missing_images"] = max(0, int(len(dataframe)) - matched)
    elif "image_id" not in dataframe.columns:
        summary["errors"].append("metadata.csv does not contain an 'image_id' column")

    return summary


@app.get("/")
def health() -> Any:
    return jsonify(
        {
            "service": "clinic-fl-backend",
            "status": "ok",
            "clinic_id": CLINIC_ID,
            "client_running": _process_is_running(),
        }
    )


@app.get("/status")
def status() -> Any:
    with _state_lock:
        proc = _process
        running = _process_is_running_unlocked()
        pid = proc.pid if running and proc is not None else None
        return_code = None if proc is None else proc.poll()

    return jsonify(
        {
            "clinic_id": CLINIC_ID,
            "running": running,
            "pid": pid,
            "return_code": return_code,
            "client_script": str(CLIENT_SCRIPT),
            "server_address": FLOWER_SERVER_ADDRESS,
            "metadata_path": str(METADATA_PATH),
            "data_dir": str(DATA_DIR),
            "backend_port": BACKEND_PORT,
            "backend_bind": f"{BACKEND_HOST}:{BACKEND_PORT}",
            "central_backend_url": CENTRAL_BACKEND_URL,
        }
    )


@app.route("/start_client", methods=["GET", "POST"])
def start_client() -> Any:
    global _process, _reader_thread

    if not CLIENT_SCRIPT.is_file():
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"client.py was not found: {CLIENT_SCRIPT}",
                }
            ),
            404,
        )

    with _state_lock:
        if _process_is_running_unlocked():
            return jsonify(
                {
                    "status": "client already running",
                    "running": True,
                    "pid": _process.pid if _process else None,
                }
            )

        _logs.clear()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["FLOWER_SERVER_ADDRESS"] = FLOWER_SERVER_ADDRESS
        env["CLINIC_ID"] = CLINIC_ID
        env["CLINIC_METADATA_PATH"] = str(METADATA_PATH)
        env["CLINIC_DATA_DIR"] = str(DATA_DIR)

        creationflags = 0
        if os.name == "nt" and hasattr(sp, "CREATE_NEW_PROCESS_GROUP"):
            creationflags = sp.CREATE_NEW_PROCESS_GROUP

        try:
            _process = sp.Popen(
                [sys.executable, "-u", str(CLIENT_SCRIPT)],
                cwd=str(APP_DIR),
                stdout=sp.PIPE,
                stderr=sp.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creationflags,
            )
        except OSError as exc:
            _process = None
            return jsonify({"status": "error", "message": str(exc)}), 500

        _reader_thread = threading.Thread(
            target=_capture_logs,
            args=(_process,),
            daemon=True,
            name=f"{CLINIC_ID}-client-log-reader",
        )
        _reader_thread.start()
        pid = _process.pid

    _ensure_heartbeat_thread()
    _post_central("/register_client", _heartbeat_payload("running"))
    _append_log(f"[backend] Started {CLINIC_ID} Flower client (PID {pid}).")
    return jsonify({"status": "client started", "running": True, "pid": pid})


@app.route("/stop_client", methods=["GET", "POST"])
def stop_client() -> Any:
    global _process

    with _state_lock:
        proc = _process

    if proc is not None and proc.poll() is None:
        _append_log("[backend] Stop requested by clinic dashboard.")
        _terminate_process(proc)

    with _state_lock:
        if _process is proc:
            _process = None

    _post_central("/unregister_client", _heartbeat_payload("stopped"))
    return jsonify({"status": "stopped", "running": False})


@app.route("/clear_logs", methods=["GET", "POST"])
def clear_logs() -> Any:
    with _state_lock:
        _logs.clear()
    return jsonify({"status": "logs cleared"})


@app.get("/logs")
def get_logs() -> Any:
    with _state_lock:
        lines = list(_logs)
        running = _process_is_running_unlocked()
    return jsonify({"log": "\n".join(lines), "lines": lines, "running": running})


@app.get("/dataset_summary")
def dataset_summary() -> Any:
    return jsonify(_dataset_summary())


def start_backend() -> None:
    _ensure_heartbeat_thread()
    app.run(host=BACKEND_HOST, port=BACKEND_PORT, threaded=True, use_reloader=False)


if __name__ == "__main__":
    start_backend()
