"""Flask control service for the central Flower server.

The service starts/stops ``server.py``, captures its stdout/stderr, and receives
heartbeats from clinic backends so the Streamlit dashboard can show live state.
All paths and ports are relative/configurable; no machine-specific paths are
required.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any
import os
import subprocess as sp
import sys
import threading
import time

from flask import Flask, jsonify, request

APP_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = Path(
    os.getenv("FLOWER_SERVER_SCRIPT", str(APP_DIR / "server.py"))
).expanduser().resolve()
# Bind on all interfaces so remote clinic machines can send heartbeats.
# The Streamlit UI can still call this backend through 127.0.0.1 inside the
# same machine/container.
BACKEND_HOST = os.getenv("CENTRAL_BACKEND_HOST", "0.0.0.0").strip()
BACKEND_PORT = int(os.getenv("CENTRAL_BACKEND_PORT", "5000"))
LOG_MAX_LINES = max(100, int(os.getenv("FL_LOG_MAX_LINES", "3000")))
CLIENT_TIMEOUT_SECONDS = max(4.0, float(os.getenv("CLIENT_HEARTBEAT_TIMEOUT", "8")))

_expected_count = max(1, int(os.getenv("FL_NUM_CLIENTS", "3")))
_expected_from_env = [
    item.strip()
    for item in os.getenv("EXPECTED_CLINICS", "").split(",")
    if item.strip()
]
EXPECTED_CLINICS = _expected_from_env or [
    f"clinic_{index}" for index in range(1, _expected_count + 1)
]

app = Flask(__name__)

_state_lock = threading.RLock()
_logs: deque[str] = deque(maxlen=LOG_MAX_LINES)
_process: sp.Popen[str] | None = None
_process_thread: threading.Thread | None = None
_clients: dict[str, dict[str, Any]] = {}
_training_requested = False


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


def _capture_logs(proc: sp.Popen[str]) -> None:
    global _process

    stdout = proc.stdout
    if stdout is not None:
        for line in iter(stdout.readline, ""):
            if not line:
                break
            _append_log(line)

    return_code = proc.wait()
    _append_log(f"[backend] Flower server process exited with code {return_code}.")
    with _state_lock:
        if _process is proc:
            _process = None


def _terminate_process(proc: sp.Popen[str]) -> None:
    if proc.poll() is not None:
        return

    try:
        if os.name == "nt":
            # Stop the complete process tree on Windows (server plus children).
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


def _normalise_clinic_id(value: Any) -> str:
    return str(value or "").strip().lower().replace(" ", "_")


def _client_is_connected(record: dict[str, Any], now: float | None = None) -> bool:
    now = time.time() if now is None else now
    last_seen = float(record.get("last_seen", 0.0))
    return bool(record.get("running")) and (now - last_seen) <= CLIENT_TIMEOUT_SECONDS


def _update_client(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    clinic_id = _normalise_clinic_id(payload.get("clinic_id"))
    if not clinic_id:
        return None, "clinic_id is required"

    now = time.time()
    with _state_lock:
        previous = _clients.get(clinic_id, {})
        record = {
            **previous,
            "clinic_id": clinic_id,
            "running": bool(payload.get("running", True)),
            "status": str(payload.get("status", "running")),
            "backend_url": str(payload.get("backend_url", "")),
            "server_address": str(payload.get("server_address", "")),
            "pid": payload.get("pid"),
            "last_seen": now,
        }
        _clients[clinic_id] = record
    return record, None


@app.get("/")
def health() -> Any:
    return jsonify(
        {
            "service": "central-fl-backend",
            "status": "ok",
            "server_running": _process_is_running(),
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
            "running": running,
            "pid": pid,
            "return_code": return_code,
            "server_script": str(SERVER_SCRIPT),
            "expected_clinics": EXPECTED_CLINICS,
            "backend_bind": f"{BACKEND_HOST}:{BACKEND_PORT}",
            "flower_bind": os.getenv("FLOWER_SERVER_BIND_ADDRESS", "0.0.0.0:8080"),
        }
    )


@app.route("/start_server", methods=["GET", "POST"])
def start_server() -> Any:
    global _process, _process_thread, _training_requested

    if not SERVER_SCRIPT.is_file():
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"server.py was not found: {SERVER_SCRIPT}",
                }
            ),
            404,
        )

    with _state_lock:
        if _process_is_running_unlocked():
            return jsonify(
                {
                    "status": "server already running",
                    "running": True,
                    "pid": _process.pid if _process else None,
                }
            )

        _logs.clear()
        _training_requested = False
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        creationflags = 0
        if os.name == "nt" and hasattr(sp, "CREATE_NEW_PROCESS_GROUP"):
            creationflags = sp.CREATE_NEW_PROCESS_GROUP

        try:
            _process = sp.Popen(
                [sys.executable, "-u", str(SERVER_SCRIPT)],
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

        _process_thread = threading.Thread(
            target=_capture_logs,
            args=(_process,),
            daemon=True,
            name="flower-server-log-reader",
        )
        _process_thread.start()
        pid = _process.pid

    _append_log(f"[backend] Started Flower server process (PID {pid}).")
    return jsonify({"status": "server started", "running": True, "pid": pid})


@app.route("/stop_server", methods=["GET", "POST"])
def stop_server() -> Any:
    global _process, _training_requested

    with _state_lock:
        proc = _process
        _training_requested = False

    if proc is not None and proc.poll() is None:
        _append_log("[backend] Stop requested by dashboard.")
        _terminate_process(proc)

    with _state_lock:
        if _process is proc:
            _process = None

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


@app.route("/register_client", methods=["POST"])
def register_client() -> Any:
    payload = request.get_json(silent=True) or {}
    record, error = _update_client(payload)
    if error:
        return jsonify({"status": "error", "message": error}), 400
    _append_log(f"[backend] Registered {record['clinic_id']} dashboard heartbeat.")
    return jsonify({"status": "registered", "clinic_id": record["clinic_id"]})


@app.route("/client_heartbeat", methods=["POST"])
def client_heartbeat() -> Any:
    payload = request.get_json(silent=True) or {}
    record, error = _update_client(payload)
    if error:
        return jsonify({"status": "error", "message": error}), 400
    return jsonify({"status": "ok", "clinic_id": record["clinic_id"]})


@app.route("/unregister_client", methods=["POST"])
def unregister_client() -> Any:
    payload = request.get_json(silent=True) or {}
    clinic_id = _normalise_clinic_id(payload.get("clinic_id"))
    if not clinic_id:
        return jsonify({"status": "error", "message": "clinic_id is required"}), 400

    with _state_lock:
        record = _clients.setdefault(clinic_id, {"clinic_id": clinic_id})
        record.update(
            {
                "running": False,
                "status": str(payload.get("status", "stopped")),
                "last_seen": time.time(),
            }
        )
    _append_log(f"[backend] {clinic_id} reported stopped/disconnected.")
    return jsonify({"status": "unregistered", "clinic_id": clinic_id})


@app.get("/client_status")
def client_status() -> Any:
    now = time.time()
    with _state_lock:
        result = {
            clinic_id: _client_is_connected(_clients.get(clinic_id, {}), now)
            for clinic_id in EXPECTED_CLINICS
        }
    return jsonify(result)


@app.get("/client_details")
def client_details() -> Any:
    now = time.time()
    with _state_lock:
        details = []
        for clinic_id in sorted(set(EXPECTED_CLINICS) | set(_clients)):
            record = dict(_clients.get(clinic_id, {"clinic_id": clinic_id}))
            record["connected"] = _client_is_connected(record, now)
            if record.get("last_seen"):
                record["seconds_since_heartbeat"] = round(
                    now - float(record["last_seen"]), 2
                )
            details.append(record)
    return jsonify({"clients": details})


@app.route("/start_training", methods=["GET", "POST"])
def start_training() -> Any:
    """Acknowledge the existing UI control without changing Flower semantics.

    The traditional Flower server begins rounds automatically as soon as its
    minimum number of clients is available. This endpoint validates readiness
    and records the dashboard action; it does not launch a second process.
    """

    global _training_requested

    if not _process_is_running():
        return (
            jsonify({"status": "error", "message": "Flower server is not running"}),
            409,
        )

    statuses = client_status().get_json() or {}
    missing = [clinic_id for clinic_id, connected in statuses.items() if not connected]
    if missing:
        return (
            jsonify(
                {
                    "status": "waiting",
                    "message": "Waiting for clinic clients",
                    "missing": missing,
                }
            ),
            409,
        )

    with _state_lock:
        _training_requested = True
    _append_log(
        "[backend] All clinic clients are active. Flower controls round execution "
        "automatically once they connect."
    )
    return jsonify(
        {
            "status": "ready",
            "message": "All clinics active; Flower round execution is automatic.",
        }
    )


def start_backend() -> None:
    app.run(host=BACKEND_HOST, port=BACKEND_PORT, threaded=True, use_reloader=False)


if __name__ == "__main__":
    start_backend()
