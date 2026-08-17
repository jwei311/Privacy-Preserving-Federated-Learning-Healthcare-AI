"""Clinic-specific Streamlit dashboard for the federated skin-lesion demo."""

from __future__ import annotations

from pathlib import Path
import html
import os
import subprocess as sp
import sys
import time

import pandas as pd
from PIL import Image
import requests
import streamlit as st


st.set_page_config(
    page_title="Clinic 2 FL Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from evaluation import (
    DEFAULT_AKIEC_THRESHOLD,
    DEFAULT_MEL_THRESHOLD,
    DEFAULT_MODEL_DIR,
    predict_image_safe,
)


# =========================================================
# Runtime configuration
# =========================================================

APP_DIR = Path(__file__).resolve().parent
CLINIC_ID = "clinic_2"
CLINIC_LABEL = "Clinic 2"
CLINIC_NUMBER = 2

BACKEND_PORT = int(os.getenv("CLINIC_BACKEND_PORT", "5002"))
BACKEND_URL = os.getenv(
    "CLINIC_BACKEND_URL", f"http://127.0.0.1:{BACKEND_PORT}"
).rstrip("/")
CENTRAL_SERVER_HOST = os.getenv("CENTRAL_SERVER_HOST", "127.0.0.1").strip()
FLOWER_SERVER_PORT = int(os.getenv("FLOWER_SERVER_PORT", "8080"))
FLOWER_SERVER_ADDRESS = os.getenv(
    "FLOWER_SERVER_ADDRESS",
    f"{CENTRAL_SERVER_HOST}:{FLOWER_SERVER_PORT}",
).strip()
RUN_BACKEND_SCRIPT = Path(
    os.getenv("CLINIC_BACKEND_SCRIPT", str(APP_DIR / "run_backend.py"))
).expanduser().resolve()

# evaluation.py owns the shared model and threshold defaults.
MODEL_DIR = Path(os.getenv("FL_MODEL_DIR", str(DEFAULT_MODEL_DIR))).expanduser().resolve()
LOCAL_MODEL_FILENAME = os.getenv(
    "CLINIC_LOCAL_MODEL_FILENAME", f"{CLINIC_ID}_model.pth"
).strip()
FEDERATED_MODEL_FILENAME = os.getenv(
    "FEDERATED_MODEL_FILENAME", "federated_models.pth"
).strip()

# =========================================================
# Page sizing and visual design
# =========================================================

st.markdown(
    """
<style>
.block-container {
    padding-top: 1.5rem;
    max-width: 1200px;
}
.stButton > button {
    width: 100%;
    font-weight: bold;
    border-radius: 6px;
}
.terminal-box {
    background-color: #1e1e1e;
    color: #4af626;
    padding: 15px;
    border-radius: 6px;
    font-family: 'Courier New', Courier, monospace;
    height: 260px;
    overflow-y: auto;
    margin-bottom: 20px;
    white-space: pre-wrap;
    border: 1px solid #333;
}
.hero-banner {
    background: linear-gradient(90deg, #1f2937 0%, #111827 100%);
    padding: 20px;
    border-radius: 10px;
    color: white;
    margin-bottom: 22px;
    border-left: 5px solid #3b82f6;
}
.model-card {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    padding: 12px;
    border-radius: 8px;
    margin-top: 8px;
}
</style>
""",
    unsafe_allow_html=True,
)


# =========================================================
# Session state
# =========================================================

if "backend_started" not in st.session_state:
    st.session_state.backend_started = False
if "backend_process" not in st.session_state:
    st.session_state.backend_process = None
if "client_running" not in st.session_state:
    st.session_state.client_running = False
if "client_log" not in st.session_state:
    st.session_state.client_log = "System Idle. Waiting for execution command..."
if "client_message" not in st.session_state:
    st.session_state.client_message = ""
if "diagnostic_akiec_threshold" not in st.session_state:
    st.session_state.diagnostic_akiec_threshold = DEFAULT_AKIEC_THRESHOLD
if "diagnostic_mel_threshold" not in st.session_state:
    st.session_state.diagnostic_mel_threshold = DEFAULT_MEL_THRESHOLD


# =========================================================
# Backend communication
# =========================================================

def backend_alive() -> bool:
    try:
        response = requests.get(f"{BACKEND_URL}/", timeout=1)
        return response.ok
    except requests.RequestException:
        return False


def start_backend() -> None:
    """Start this clinic's Flask backend when it is not already running."""
    existing = st.session_state.backend_process
    if existing is not None and existing.poll() is not None:
        st.session_state.backend_process = None
        st.session_state.backend_started = False

    if backend_alive() or st.session_state.backend_process is not None:
        return

    if not RUN_BACKEND_SCRIPT.is_file():
        return

    env = os.environ.copy()
    env["CLINIC_ID"] = CLINIC_ID
    env["CLINIC_BACKEND_PORT"] = str(BACKEND_PORT)
    env.setdefault("CLINIC_BACKEND_HOST", "0.0.0.0")
    env["FLOWER_SERVER_ADDRESS"] = FLOWER_SERVER_ADDRESS

    creationflags = 0
    if os.name == "nt" and hasattr(sp, "CREATE_NEW_PROCESS_GROUP"):
        creationflags = sp.CREATE_NEW_PROCESS_GROUP

    st.session_state.backend_process = sp.Popen(
        [sys.executable, str(RUN_BACKEND_SCRIPT)],
        cwd=str(APP_DIR),
        env=env,
        stdout=sp.DEVNULL,
        stderr=sp.DEVNULL,
        creationflags=creationflags,
    )
    st.session_state.backend_started = True

    deadline = time.time() + 3.0
    while time.time() < deadline and not backend_alive():
        time.sleep(0.1)


def request_json(method: str, endpoint: str, timeout: float = 3.0) -> dict:
    response = requests.request(method, f"{BACKEND_URL}{endpoint}", timeout=timeout)
    try:
        payload = response.json()
    except ValueError:
        payload = {"message": response.text}

    if not response.ok:
        raise RuntimeError(
            payload.get("message", f"Backend returned {response.status_code}")
        )
    return payload


def refresh_backend_state() -> None:
    if not backend_alive():
        return

    try:
        status_payload = request_json("GET", "/status", timeout=1.5)
        st.session_state.client_running = bool(status_payload.get("running"))

        logs_payload = request_json("GET", "/logs", timeout=1.5)
        log_text = logs_payload.get("log", "")
        if log_text:
            st.session_state.client_log = log_text
        elif not st.session_state.client_running:
            st.session_state.client_log = (
                "System Idle. Waiting for execution command..."
            )
    except (requests.RequestException, RuntimeError):
        pass


def render_terminal(text: str) -> str:
    safe_text = html.escape(text or "System Idle. Waiting for execution command...")
    return f"<div class='terminal-box'>{safe_text}</div>"


start_backend()
refresh_backend_state()


# =========================================================
# Dataset helpers
# =========================================================

@st.cache_data(show_spinner=False, ttl=5)
def get_dataset_summary(backend_url: str) -> dict:
    response = requests.get(f"{backend_url}/dataset_summary", timeout=30)
    response.raise_for_status()
    return response.json()


# =========================================================
# Diagnostic model helpers
# =========================================================

def _candidate_model_roots() -> list[Path]:
    """Return model roots in priority order, including portable fallbacks."""
    roots = [
        MODEL_DIR,
        APP_DIR / "model",
    ]
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root).lower()
        if key not in seen:
            unique.append(root)
            seen.add(key)
    return unique


def resolve_model_file(filename: str) -> Path:
    """Use the first existing allowed checkpoint, else show the configured path."""
    roots = _candidate_model_roots()
    for root in roots:
        candidate = root / filename
        if candidate.is_file():
            return candidate.resolve()
    return roots[0] / filename


def allowed_model_options() -> dict[str, Path]:
    """Expose only this clinic's local model and the federated model."""
    return {
        f"{CLINIC_LABEL} local model ({LOCAL_MODEL_FILENAME})": resolve_model_file(
            LOCAL_MODEL_FILENAME
        ),
        f"Federated global model ({FEDERATED_MODEL_FILENAME})": resolve_model_file(
            FEDERATED_MODEL_FILENAME
        ),
    }


# =========================================================
# Top navigation
# =========================================================

st.markdown(
    f"<div style='text-align:center;'><h2>{html.escape(CLINIC_LABEL)} Dashboard</h2></div>",
    unsafe_allow_html=True,
)

control_tab, data_tab, diagnostic_tab = st.tabs(
    ["Control Panel", "Local Dataset", "Clinical Diagnostic Portal"]
)


# ---------------------------------------------------------
# TAB 1: Flower client control and system logs
# ---------------------------------------------------------
with control_tab:

    col_btn, col_term = st.columns([1, 2])

    with col_btn:
        st.subheader("Control Panel")

        if st.button("Run client", key="run_client_button",use_container_width=True):
            try:
                result = request_json("POST", "/start_client")
                st.session_state.client_running = bool(result.get("running", True))
                st.session_state.client_message = result.get(
                    "status", "client.py is running"
                )
                st.rerun()
            except (requests.RequestException, RuntimeError) as exc:
                st.error(f"Failed to trigger client: {exc}")

        if st.button("Stop client", key="stop_client_button", use_container_width=True):
            try:
                result = request_json("POST", "/stop_client")
                st.session_state.client_running = bool(result.get("running", False))
                st.session_state.client_message = result.get(
                    "status", "client.py is stopped"
                )
                st.rerun()
            except (requests.RequestException, RuntimeError) as exc:
                st.error(f"Stop failed: {exc}")

        status = st.empty()
        if not backend_alive():
            status.warning(f"Backend is starting on port {BACKEND_PORT}...")
        elif st.session_state.client_running:
            status.success("client.py is running")
        else:
            status.info(st.session_state.client_message or "client.py is stopped")

        st.caption(f"Clinic backend: {BACKEND_URL}")

    with col_term:
        st.subheader("System Logs")
        

        st.markdown(
            render_terminal(st.session_state.client_log),
            unsafe_allow_html=True,
        )

        st.download_button(
            "Download logs",
            data=st.session_state.client_log,
            file_name=f"{CLINIC_ID}_flower_logs.txt",
            mime="text/plain",
            use_container_width=False,
        )


# ---------------------------------------------------------
# TAB 2: Local dataset overview
# ---------------------------------------------------------
with data_tab:

    if backend_alive():
        try:
            if st.button(
                "Refresh dataset summary",
                key="refresh_dataset_summary",
                use_container_width=False,
            ):
                get_dataset_summary.clear()

            summary = get_dataset_summary(BACKEND_URL)

            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Metadata Rows", int(summary.get("rows", 0)))
            d2.metric("Image Files", int(summary.get("image_files", 0)))
            d3.metric("Lesion Classes", int(summary.get("classes", 0)))
            d4.metric("Missing Images", int(summary.get("missing_images", 0)))

            for error in summary.get("errors", []):
                st.warning(error)

            distribution = summary.get("class_distribution", {})
            if distribution:
                distribution_df = pd.DataFrame(
                    {
                        "Lesion Class": list(distribution.keys()),
                        "Samples": list(distribution.values()),
                    }
                ).set_index("Lesion Class")

                st.markdown("#### Local Class Distribution")
                st.bar_chart(distribution_df)

            preview = summary.get("preview", [])
            if preview:
                st.markdown("#### Metadata Preview")
                st.dataframe(pd.DataFrame(preview), use_container_width=True)

            extensions = summary.get("file_extensions", {})
            if extensions:
                with st.expander("Image file details"):
                    st.json(extensions)

            with st.expander("Resolved clinic data locations"):
                st.code(
                    f"Metadata: {summary.get('metadata_path', '')}\n"
                    f"Data: {summary.get('data_dir', '')}",
                    language=None,
                )

        except (requests.RequestException, ValueError) as exc:
            st.error(f"Unable to load clinic dataset summary: {exc}")
    else:
        st.info("The dataset summary will appear when the clinic backend is ready.")


# ---------------------------------------------------------
# TAB 3: Clinical diagnostic portal
# ---------------------------------------------------------
with diagnostic_tab:

    st.caption(
        "Research demonstration only. Model outputs and threshold flags are not "
        "a clinical diagnosis and do not replace qualified medical assessment."
    )

    model_options = allowed_model_options()
    upload_column, results_column = st.columns([1, 1])

    with upload_column:
        uploaded_image = st.file_uploader(
            "Upload Dermoscopic Image (JPG/PNG)",
            type=["jpg", "png", "jpeg"],
            key=f"{CLINIC_ID}_diagnostic_image",
        )

        selected_model_label = st.selectbox(
            "Diagnostic model",
            list(model_options.keys()),
            key=f"{CLINIC_ID}_model_selection",
        )
        selected_model_path = model_options[selected_model_label]

        st.caption(
            "This clinic can use its own local checkpoint and the shared "
            "federated_models.pth checkpoint. Both are loaded by evaluation.py."
        )

        st.markdown("---")
        st.caption(
            f"AKIEC = {DEFAULT_AKIEC_THRESHOLD:.6f}, "
            f"MEL = {DEFAULT_MEL_THRESHOLD:.6f}."
        )
        akiec_threshold = float(DEFAULT_AKIEC_THRESHOLD)
        mel_threshold = float(DEFAULT_MEL_THRESHOLD)

        classify_button = st.button(
            "Run Lesion Classification",
            type="primary",
            use_container_width=True,
            key=f"{CLINIC_ID}_run_diagnostic",
        )

    with results_column:
        st.subheader("Diagnostic Results")

        if classify_button and uploaded_image is None:
            st.error("Please upload a dermoscopic image first.")
        elif classify_button and not selected_model_path.is_file():
            st.error(f"Model checkpoint not found: `{selected_model_path}`")
        elif classify_button:
            try:
                image = Image.open(uploaded_image).convert("RGB")
                with st.spinner(
                    "Running evaluation.py inference and the AKIEC/MEL threshold rule..."
                ):
                    prediction, error = predict_image_safe(
                        checkpoint_path=selected_model_path,
                        image=image,
                        akiec_threshold=float(akiec_threshold),
                        mel_threshold=float(mel_threshold),
                    )

                if error or prediction is None:
                    st.error(f"Diagnostic inference failed: {error or 'Unknown error'}")
                else:
                    probability_map = prediction["probabilities"]
                    raw_class = prediction["raw_predicted_class"]
                    raw_probability = prediction["raw_predicted_probability"]
                    final_class = prediction["threshold_predicted_class"]
                    final_probability = prediction["threshold_predicted_probability"]
                    akiec_probability = prediction["akiec_probability"]
                    mel_probability = prediction["mel_probability"]
                    prediction_overridden = prediction["prediction_overridden"]
                    triggered_classes = prediction["cancer_triggered_classes"]

                    st.image(
                        image,
                        caption="Uploaded dermoscopic image",
                        use_container_width=True,
                    )
                    st.caption(
                        f"Model: {prediction['checkpoint_name']} | "
                        f"Branch: {prediction['checkpoint_type']} | "
                        f"Architecture: {prediction['architecture']} | "
                        f"Device: {prediction['device']}"
                    )

                    metric_1, metric_2, metric_3, metric_4 = st.columns(4)
                    metric_1.metric(
                        "Raw Argmax",
                        raw_class.upper(),
                        delta=f"{raw_probability * 100:.2f}% confidence",
                        delta_color="off",
                    )
                    metric_2.metric(
                        "Final Threshold Prediction",
                        final_class.upper(),
                        delta=(
                            "Override applied"
                            if prediction_overridden
                            else "No class change"
                        ),
                        delta_color="off",
                    )
                    metric_3.metric(
                        "AKIEC Probability",
                        f"{akiec_probability * 100:.2f}%",
                    )
                    metric_4.metric(
                        "MEL Probability",
                        f"{mel_probability * 100:.2f}%",
                    )

                    if prediction["cancer_threshold_reached"]:
                        trigger_labels = ", ".join(
                            label.upper() for label in triggered_classes
                        )
                        st.error("Research Cancer-Risk Flag: threshold reached")
                        st.markdown(
                            f"### Final Threshold-Adjusted Prediction: "
                            f"{final_class.upper()}"
                        )
                        st.markdown(
                            f"Raw argmax was **{raw_class.upper()}** "
                            f"({raw_probability * 100:.2f}%). Triggered threshold(s): "
                            f"**{trigger_labels}**. The shared evaluation rule compares "
                            f"AKIEC={akiec_probability * 100:.2f}% with "
                            f"MEL={mel_probability * 100:.2f}% and selects "
                            f"**{final_class.upper()}**. Final displayed probability: "
                            f"{final_probability * 100:.2f}%."
                        )
                    else:
                        st.success("Cancer-risk thresholds were not reached")
                        st.markdown(
                            f"Final prediction remains the raw argmax: "
                            f"**{final_class.upper()}** "
                            f"({final_probability * 100:.2f}%). AKIEC was "
                            f"{akiec_probability * 100:.2f}% and MEL was "
                            f"{mel_probability * 100:.2f}%, both below their "
                            "configured thresholds."
                        )

                    st.write("---")
                    st.write("Probability Distribution:")
                    chart_data = pd.DataFrame(
                        {
                            "Lesion Class": [
                                name.upper() for name in prediction["class_names"]
                            ],
                            "Confidence (%)": [
                                probability_map[name] * 100.0
                                for name in prediction["class_names"]
                            ],
                        }
                    ).set_index("Lesion Class")
                    st.bar_chart(chart_data)

            except Exception as exc:
                st.error(f"Diagnostic inference failed: {exc}")
        else:
            st.info(
                "Upload a lesion image, choose the local or federated model"
            )

# Keep the client telemetry current without the old blocking while-loop.
if st.session_state.client_running:
    time.sleep(2)
    st.rerun()
