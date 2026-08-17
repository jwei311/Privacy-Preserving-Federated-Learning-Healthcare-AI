"""Central Streamlit dashboard for the Flower skin-lesion demonstration.

Model evaluation and single-image inference are implemented in evaluation.py.
"""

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

from evaluation import (
    DEFAULT_AKIEC_THRESHOLD,
    DEFAULT_CLASS_NAMES,
    DEFAULT_MEL_THRESHOLD,
    DEFAULT_MODEL_DIR,
    DEFAULT_TEST_IMAGE_DIR,
    DEFAULT_TEST_METADATA_PATH,
    checkpoint_metadata,
    evaluate_checkpoint_safe,
    predict_image_safe,
    thresholds_for_checkpoint,
)


# ---------------------------------------------------------
# 1. GLOBAL ENVIRONMENT & PATH CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="FL Skin Lesion FYP Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(
    os.getenv("FL_MODEL_DIR", str(DEFAULT_MODEL_DIR))
).expanduser().resolve()
TEST_METADATA_PATH = Path(
    os.getenv("FL_TEST_METADATA_PATH", str(DEFAULT_TEST_METADATA_PATH))
).expanduser().resolve()
TEST_IMG_DIR = Path(
    os.getenv("FL_TEST_IMAGE_DIR", str(DEFAULT_TEST_IMAGE_DIR))
).expanduser().resolve()

BACKEND_PORT = int(os.getenv("CENTRAL_BACKEND_PORT", "5000"))
BACKEND_URL = os.getenv(
    "CENTRAL_BACKEND_URL", f"http://127.0.0.1:{BACKEND_PORT}"
).rstrip("/")
RUN_BACKEND_SCRIPT = Path(
    os.getenv("CENTRAL_BACKEND_SCRIPT", str(APP_DIR / "run_backend.py"))
).expanduser().resolve()

CLASS_NAMES = DEFAULT_CLASS_NAMES


# Custom CSS (original design retained)
st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; max-width: 1200px; }
    .stButton>button { width: 100%; font-weight: bold; border-radius: 6px; }
    .terminal-box {
        background-color: #1e1e1e; color: #4af626; padding: 15px;
        border-radius: 6px; font-family: 'Courier New', Courier, monospace;
        height: 260px; overflow-y: auto; border: 1px solid #333; margin-bottom: 20px;
        white-space: pre-wrap;
    }
    .hero-banner {
        background: linear-gradient(90deg, #1f2937 0%, #111827 100%);
        padding: 20px; border-radius: 10px; color: white; margin-bottom: 25px;
        border-left: 5px solid #3b82f6;
    }
    .ablation-card {
        background-color: #f8fafc; border: 1px solid #e2e8f0;
        padding: 15px; border-radius: 8px; margin-top: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. MODEL DISCOVERY AND CACHED EVALUATION CALLS
# ---------------------------------------------------------
def discover_model_checkpoints() -> list[Path]:
    """Discover every .pt/.pth checkpoint inside the configured models folder."""

    candidates: list[Path] = []

    # An exact checkpoint may still be supplied for one-off diagnostic use.
    configured_checkpoint = os.getenv("DIAGNOSTIC_MODEL_PATH", "").strip()
    if configured_checkpoint:
        candidates.append(Path(configured_checkpoint).expanduser())

    # The central dashboard reads all checkpoints from MODEL_DIR. Recursive
    # discovery also supports optional subfolders without hardcoding filenames.
    if MODEL_DIR.is_dir():
        candidates.extend(MODEL_DIR.rglob("*.pt"))
        candidates.extend(MODEL_DIR.rglob("*.pth"))

    unique: dict[str, Path] = {}
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved.is_file():
            unique[str(resolved).casefold()] = resolved

    return sorted(
        unique.values(),
        key=lambda path: (path.name.casefold(), str(path).casefold()),
    )


def choose_diagnostic_checkpoint(checkpoints: list[Path]) -> Path | None:
    """Prefer the federated model for the central diagnostic portal."""

    if not checkpoints:
        return None
    preferred = [
        path
        for path in checkpoints
        if any(token in path.name.lower() for token in ("federated", "fedprox"))
    ]
    return preferred[0] if preferred else checkpoints[0]


@st.cache_data(show_spinner=False)
def evaluate_checkpoint_cached(
    checkpoint_path: str,
    modified_time: float,
    metadata_path: str,
    image_dir: str,
    akiec_threshold: float,
    mel_threshold: float,
):
    """Cache evaluation results by model, data paths, and threshold settings."""

    del modified_time
    return evaluate_checkpoint_safe(
        checkpoint_path=checkpoint_path,
        test_metadata_path=metadata_path,
        test_image_dir=image_dir,
        akiec_threshold=akiec_threshold,
        mel_threshold=mel_threshold,
    )


THRESHOLD_DEFAULTS = {
    "evaluation_akiec_threshold": float(DEFAULT_AKIEC_THRESHOLD),
    "evaluation_mel_threshold": float(DEFAULT_MEL_THRESHOLD),
    "diagnostic_akiec_threshold": float(DEFAULT_AKIEC_THRESHOLD),
    "diagnostic_mel_threshold": float(DEFAULT_MEL_THRESHOLD),
}

for threshold_key, threshold_default in THRESHOLD_DEFAULTS.items():
    if threshold_key not in st.session_state:
        st.session_state[threshold_key] = threshold_default


def reset_threshold_pair(akiec_key: str, mel_key: str) -> None:
    """Restore one pair of AKIEC/MEL sliders to the research defaults."""

    st.session_state[akiec_key] = float(DEFAULT_AKIEC_THRESHOLD)
    st.session_state[mel_key] = float(DEFAULT_MEL_THRESHOLD)


# ---------------------------------------------------------
# 3. SESSION STATE AND FLASK BACKEND CONTROL
# ---------------------------------------------------------
if "server_running" not in st.session_state:
    st.session_state.server_running = False
if "server_log" not in st.session_state:
    st.session_state.server_log = (
        f"System Idle. Dashboard connected to backend microservice port {BACKEND_PORT}."
    )
if "client_connected" not in st.session_state:
    st.session_state.client_connected = {
        "clinic_1": False,
        "clinic_2": False,
        "clinic_3": False,
    }
if "central_backend_process" not in st.session_state:
    st.session_state.central_backend_process = None


def backend_alive() -> bool:
    try:
        response = requests.get(f"{BACKEND_URL}/", timeout=1)
        return response.ok
    except requests.RequestException:
        return False


def start_backend_if_needed() -> None:
    process = st.session_state.central_backend_process
    if process is not None and process.poll() is not None:
        st.session_state.central_backend_process = None

    if backend_alive() or st.session_state.central_backend_process is not None:
        return
    if not RUN_BACKEND_SCRIPT.is_file():
        return

    env = os.environ.copy()
    env["CENTRAL_BACKEND_PORT"] = str(BACKEND_PORT)
    env.setdefault("CENTRAL_BACKEND_HOST", "0.0.0.0")
    creationflags = 0
    if os.name == "nt" and hasattr(sp, "CREATE_NEW_PROCESS_GROUP"):
        creationflags = sp.CREATE_NEW_PROCESS_GROUP

    st.session_state.central_backend_process = sp.Popen(
        [sys.executable, str(RUN_BACKEND_SCRIPT)],
        cwd=str(APP_DIR),
        env=env,
        stdout=sp.DEVNULL,
        stderr=sp.DEVNULL,
        creationflags=creationflags,
    )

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
        raise RuntimeError(payload.get("message", f"Backend returned {response.status_code}"))
    return payload


def render_terminal(text: str) -> str:
    return f"<div class='terminal-box'>{html.escape(text or '')}</div>"


start_backend_if_needed()
if backend_alive():
    try:
        status_payload = request_json("GET", "/status", timeout=1.5)
        st.session_state.server_running = bool(status_payload.get("running"))
        connection_payload = request_json("GET", "/client_status", timeout=1.5)
        for clinic_id in st.session_state.client_connected:
            st.session_state.client_connected[clinic_id] = bool(
                connection_payload.get(clinic_id, False)
            )
        logs_payload = request_json("GET", "/logs", timeout=1.5)
        if logs_payload.get("log"):
            st.session_state.server_log = logs_payload["log"]
    except (requests.RequestException, RuntimeError):
        pass


# =========================================================
# 4. STREAMLIT TABS LAYOUT (ORIGINAL DESIGN RETAINED)
# =========================================================
tab1, tab2, tab3 = st.tabs(
    [
        "Federated Learning Orchestration Hub",
        "Performance Matrix Comparison",
        "Clinical Diagnostic Portal",
    ]
)


# --- TAB 1: FL Orchestration Hub ---
with tab1:

    st.markdown("#### Client Connection Status")
    try:
        connection_response = request_json("GET", "/client_status", timeout=1.5)
        for clinic_id in st.session_state.client_connected:
            st.session_state.client_connected[clinic_id] = bool(
                connection_response.get(clinic_id, False)
            )
    except (requests.RequestException, RuntimeError):
        pass

    clinic_1_column, clinic_2_column, clinic_3_column = st.columns(3)
    clinic_status = st.session_state.client_connected
    with clinic_1_column:
        if clinic_status.get("clinic_1", False):
            st.success("Clinic 1: Running")
        else:
            st.info("Clinic 1: Not Running")
    with clinic_2_column:
        if clinic_status.get("clinic_2", False):
            st.success("Clinic 2: Running")
        else:
            st.info("Clinic 2: Not Running")
    with clinic_3_column:
        if clinic_status.get("clinic_3", False):
            st.success("Clinic 3: Running")
        else:
            st.info("Clinic 3: Not Running")
    st.divider()

    control_column, terminal_column = st.columns([1, 2])
    with control_column:
        st.subheader("Control Panel")

        if st.button("Start Central Server", type="primary", use_container_width=True):
            try:
                result = request_json("POST", "/start_server")
                st.session_state.server_running = bool(result.get("running", True))
                st.session_state.server_log = (
                    "> Central server started, entering listening state, waiting for "
                    "clinic client connections."
                )
                st.rerun()
            except (requests.RequestException, RuntimeError) as exc:
                st.error(f"Failed to connect to backend: {exc}")

        all_clients_connected = all(st.session_state.client_connected.values())
        run_train_disabled = not (
            st.session_state.server_running and all_clients_connected
        )

        if st.button("Stop Server", use_container_width=True):
            try:
                request_json("POST", "/stop_server")
                st.session_state.server_running = False
                st.session_state.server_log += (
                    "\n> Server execution halted by user command, all client "
                    "connections dropped."
                )
                st.rerun()
            except (requests.RequestException, RuntimeError) as exc:
                st.error(f"Stop request failed: {exc}")

        status_box = st.empty()
        if st.session_state.server_running:
            status_box.success("RUNNING")
        else:
            status_box.info("STANDBY")

    with terminal_column:
        st.subheader("Live Telemetry Logs")
        terminal_output = st.empty()
        terminal_output.markdown(
            render_terminal(st.session_state.server_log), unsafe_allow_html=True
        )
        if st.session_state.server_running:
            if not backend_alive():
                terminal_output.markdown(
                    render_terminal("Waiting for Flask backend microservice to respond..."),
                    unsafe_allow_html=True,
                )
            else:
                try:
                    logs = request_json("GET", "/logs", timeout=2)
                    st.session_state.server_log = logs.get(
                        "log", st.session_state.server_log
                    )
                    st.session_state.server_running = bool(
                        logs.get("running", st.session_state.server_running)
                    )
                    terminal_output.markdown(
                        render_terminal(st.session_state.server_log),
                        unsafe_allow_html=True,
                    )
                except (requests.RequestException, RuntimeError):
                    pass


# --- TAB 2: Performance Matrix (evaluation.py) ---
with tab2:

    discovered_checkpoints = discover_model_checkpoints()
    model_checkpoints = {
        path.name: checkpoint_metadata(path) for path in discovered_checkpoints
    }

    if not model_checkpoints:
        st.warning(
            f"No .pt/.pth model was discovered in `{MODEL_DIR}`. "
            "Place checkpoints in that folder or set FL_MODEL_DIR."
        )
    else:
        selection_column, evaluate_column = st.columns([3, 1])
        with selection_column:
            selected_model_name = st.selectbox(
                "Select Training Paradigm & Checkpoint to Evaluate:",
                list(model_checkpoints.keys()),
            )
        with evaluate_column:
            st.write("")
            run_evaluation = st.button(
                "Evaluate Checkpoint Live",
                type="primary",
                use_container_width=True,
            )

        st.caption(
        f"Model directory: `{MODEL_DIR}` | "
        f"Discovered checkpoints: {len(discovered_checkpoints)}"
    )

        selected_metadata = model_checkpoints[selected_model_name]
        selected_path = Path(selected_metadata["path"])

        evaluation_akiec_threshold, evaluation_mel_threshold = (
            thresholds_for_checkpoint(selected_path)
        )

        with st.expander("Cancer threshold settings", expanded=True):
            st.caption(
                f"Fixed thresholds for `{selected_path.name}`: "
                f"AKIEC = {evaluation_akiec_threshold:.6f}, "
                f"MEL = {evaluation_mel_threshold:.6f}."
            )
            st.caption(
                "Threshold-adjusted seven-class rule: when P(AKIEC) reaches the "
                "AKIEC threshold OR P(MEL) reaches the MEL threshold, replace the "
                "raw prediction with whichever of AKIEC and MEL has the "
                "higher probability. Raw and adjusted results are reported separately."
            )

        evaluation_signature = (
            f"{selected_model_name}|{evaluation_akiec_threshold:.6f}|"
            f"{evaluation_mel_threshold:.6f}"
        )

        with st.expander("Evaluation data and model paths"):
            st.code(
                f"Model: {selected_path}\n"
                f"Test metadata: {TEST_METADATA_PATH}\n"
                f"Test images: {TEST_IMG_DIR}",
                language=None,
            )

        if run_evaluation:
            st.session_state.last_evaluated = evaluation_signature
            with st.spinner(
                f"Running the matching evaluation.py branch for `{selected_path.name}`..."
            ):
                results, error = evaluate_checkpoint_cached(
                    str(selected_path),
                    selected_path.stat().st_mtime,
                    str(TEST_METADATA_PATH),
                    str(TEST_IMG_DIR),
                    float(evaluation_akiec_threshold),
                    float(evaluation_mel_threshold),
                )
                if error:
                    st.error(
                        f"Execution Error: {error}\n\n"
                        f"Test metadata: `{TEST_METADATA_PATH}`\n\n"
                        f"Test images: `{TEST_IMG_DIR}`"
                    )
                else:
                    st.session_state.eval_results = results
                    st.success(
                        f"Successfully evaluated checkpoint: `{selected_path}`"
                    )

        if (
            "eval_results" in st.session_state
            and st.session_state.get("last_evaluated") == evaluation_signature
        ):
            result = st.session_state.eval_results
            accuracy_value = f"{result['accuracy'] * 100:.2f}%"
            macro_f1_value = f"{result['macro_f1'] * 100:.2f}%"
            loss_value = f"{result['loss']:.4f}"
            mel_f1_value = f"{result['mel_f1']:.4f}"

            metric_1, metric_2, metric_3, metric_4 = st.columns(4)
            is_federated = result["checkpoint_type"] == "federated"
            metric_1.metric(
                "Raw Accuracy",
                accuracy_value
            )
            metric_2.metric(
                "Raw Macro F1",
                macro_f1_value
            )
            metric_3.metric(
                "Test Loss",
                loss_value
            )
            metric_4.metric("Raw MEL F1", mel_f1_value)

            st.caption(
                f"Branch: {result['checkpoint_type'].title()} | "
                f"Architecture: {result['architecture']} | "
                f"Device: {result['device']} | "
                f"Test samples: {result['test_samples']} | "
                f"Saved class weights used: {result['class_weights_used']}"
            )

            threshold_adjusted = result.get("threshold_adjusted")
            if threshold_adjusted:
                st.divider()
                st.subheader("Threshold-Adjusted Evaluation")
                st.caption(
                    f"If P(AKIEC) >= {threshold_adjusted['akiec_threshold']:.6f} "
                    f"OR P(MEL) >= {threshold_adjusted['mel_threshold']:.6f}, "
                    "the final class becomes AKIEC or MEL according to whichever "
                    "has the higher probability. Otherwise the raw prediction is kept."
                )

                adjusted_1, adjusted_2, adjusted_3, adjusted_4 = st.columns(4)
                adjusted_1.metric(
                    "Adjusted Accuracy",
                    f"{threshold_adjusted['accuracy'] * 100:.2f}%",
                    delta=(
                        f"{threshold_adjusted['accuracy_delta'] * 100:+.2f} pp vs raw"
                    ),
                )
                adjusted_2.metric(
                    "Adjusted Macro F1",
                    f"{threshold_adjusted['macro_f1'] * 100:.2f}%",
                    delta=(
                        f"{threshold_adjusted['macro_f1_delta'] * 100:+.2f} pp vs raw"
                    ),
                )
                adjusted_3.metric(
                    "Adjusted AKIEC F1",
                    f"{threshold_adjusted['akiec_f1']:.4f}",
                    delta=f"{threshold_adjusted['akiec_f1_delta']:+.4f} vs raw",
                )
                adjusted_4.metric(
                    "Adjusted MEL F1",
                    f"{threshold_adjusted['mel_f1']:.4f}",
                    delta=f"{threshold_adjusted['mel_f1_delta']:+.4f} vs raw",
                )

                adjusted_5, adjusted_6, adjusted_7, adjusted_8 = st.columns(4)
                adjusted_5.metric(
                    "AKIEC Recall",
                    f"{threshold_adjusted['akiec_recall'] * 100:.2f}%",
                    delta=(
                        f"{threshold_adjusted['akiec_recall_delta'] * 100:+.2f} pp"
                    ),
                )
                adjusted_6.metric(
                    "MEL Recall",
                    f"{threshold_adjusted['mel_recall'] * 100:.2f}%",
                    delta=(
                        f"{threshold_adjusted['mel_recall_delta'] * 100:+.2f} pp"
                    ),
                )
                adjusted_7.metric(
                    "Threshold Triggered",
                    f"{threshold_adjusted['threshold_trigger_count']}",
                    delta=(
                        f"{threshold_adjusted['threshold_trigger_rate'] * 100:.2f}% of test set"
                    ),
                    delta_color="off",
                )
                adjusted_8.metric(
                    "Predictions Changed",
                    f"{threshold_adjusted['prediction_override_count']}",
                    delta=(
                        f"{threshold_adjusted['prediction_override_rate'] * 100:.2f}% of test set"
                    ),
                    delta_color="off",
                )

            if result.get("binary"):
                binary = result["binary"]
                st.divider()
                st.subheader("Cancer-Risk Threshold Evaluation")
                st.caption(
                    "Research-only binary rule from test_model.py: malignant means "
                    "AKIEC or MEL. A prediction is flagged when "
                    f"P(AKIEC) >= {binary['akiec_threshold']:.6f} OR "
                    f"P(MEL) >= {binary['mel_threshold']:.6f}. This rule was applied "
                    f"to the {binary['applied_to_checkpoint_type']} checkpoint branch."
                )
                binary_1, binary_2, binary_3, binary_4 = st.columns(4)
                binary_1.metric(
                    "Cancer Threshold Accuracy",
                    f"{binary['accuracy'] * 100:.2f}%",
                )
                binary_2.metric(
                    "Cancer Threshold F1",
                    f"{binary['f1'] * 100:.2f}%",
                )
                binary_3.metric(
                    "Sensitivity",
                    f"{binary['sensitivity'] * 100:.2f}%",
                )
                binary_4.metric(
                    "Specificity",
                    f"{binary['specificity'] * 100:.2f}%",
                )

                binary_report = {
                    key: value
                    for key, value in binary["report"].items()
                    if key in ("Benign", "Malignant")
                }
                if binary_report:
                    st.dataframe(
                        pd.DataFrame(binary_report).T,
                        use_container_width=True,
                    )

                with st.expander("Cancer Threshold Confusion Matrix"):
                    cancer_confusion = pd.DataFrame(
                        binary["confusion_matrix"],
                        index=["True Benign", "True Malignant"],
                        columns=["Predicted Benign", "Predicted Malignant"],
                    )
                    st.dataframe(cancer_confusion, use_container_width=True)

            st.divider()
            report_column, notes_column = st.columns([3, 2])
            with report_column:
                st.subheader("Per-Class Results: Raw vs Threshold-Adjusted")
                raw_tab, threshold_tab = st.tabs(
                    ["Raw Result", "Threshold-Adjusted Result"]
                )

                with raw_tab:
                    raw_report_dict = {
                        key: value
                        for key, value in result["report"].items()
                        if key in result["class_names"]
                    }
                    raw_report_dataframe = pd.DataFrame(raw_report_dict).T
                    raw_report_dataframe.index.name = "Lesion Class"
                    st.dataframe(raw_report_dataframe, use_container_width=True)

                    with st.expander("Raw Confusion Matrix"):
                        raw_confusion_dataframe = pd.DataFrame(
                            result["confusion_matrix"],
                            index=result["class_names"],
                            columns=result["class_names"],
                        )
                        raw_confusion_dataframe.index.name = "True Label"
                        st.dataframe(
                            raw_confusion_dataframe, use_container_width=True
                        )

                with threshold_tab:
                    if threshold_adjusted:
                        adjusted_report_dict = {
                            key: value
                            for key, value in threshold_adjusted["report"].items()
                            if key in result["class_names"]
                        }
                        adjusted_report_dataframe = pd.DataFrame(
                            adjusted_report_dict
                        ).T
                        adjusted_report_dataframe.index.name = "Lesion Class"
                        st.dataframe(
                            adjusted_report_dataframe, use_container_width=True
                        )

                        with st.expander(
                            "Threshold-Adjusted Confusion Matrix",
                            expanded=True,
                        ):
                            adjusted_confusion_dataframe = pd.DataFrame(
                                threshold_adjusted["confusion_matrix"],
                                index=result["class_names"],
                                columns=result["class_names"],
                            )
                            adjusted_confusion_dataframe.index.name = "True Label"
                            st.dataframe(
                                adjusted_confusion_dataframe,
                                use_container_width=True,
                            )
                    else:
                        st.info("No threshold-adjusted result was returned.")


# --- TAB 3: Diagnostic Portal (evaluation.py inference) ---
with tab3:

    st.caption(
        "Research demonstration only. A threshold flag is not a cancer diagnosis "
        "and does not replace assessment by a qualified clinician."
    )

    upload_column, results_column = st.columns([1, 1])
    with upload_column:
        st.subheader("Lesion Analysis")
        uploaded_file = st.file_uploader(
            "Upload Dermoscopic Image (JPG/PNG)",
            type=["jpg", "png", "jpeg"],
        )

        checkpoints = discover_model_checkpoints()
        diagnostic_checkpoint = None

        if checkpoints:
            diagnostic_options = {path.name: path for path in checkpoints}
            checkpoint_names = list(diagnostic_options.keys())

            default_checkpoint = choose_diagnostic_checkpoint(checkpoints)
            default_index = 0
            if default_checkpoint is not None:
                try:
                    default_index = checkpoint_names.index(default_checkpoint.name)
                except ValueError:
                    default_index = 0

            selected_diagnostic_model = st.selectbox(
                "Select Model for Diagnostic:",
                checkpoint_names,
                index=default_index,
                key="diagnostic_model_selector",
            )
            diagnostic_checkpoint = diagnostic_options[selected_diagnostic_model]

            st.caption(
                f"Diagnostic model: `{diagnostic_checkpoint.name}`"
            )
        else:
            st.warning(
                f"No .pt/.pth model was discovered in `{MODEL_DIR}`. "
                "Place the six checkpoints in that folder or set FL_MODEL_DIR."
            )

        st.markdown("---")
        if diagnostic_checkpoint is not None:
            diagnostic_akiec_threshold, diagnostic_mel_threshold = (
                thresholds_for_checkpoint(diagnostic_checkpoint)
            )
            st.caption(
                f"AKIEC = {diagnostic_akiec_threshold:.6f}, "
                f"MEL = {diagnostic_mel_threshold:.6f}."
            )
        else:
            diagnostic_akiec_threshold = float(DEFAULT_AKIEC_THRESHOLD)
            diagnostic_mel_threshold = float(DEFAULT_MEL_THRESHOLD)
            st.caption(
                f"Fallback thresholds: AKIEC = {diagnostic_akiec_threshold:.6f}, "
                f"MEL = {diagnostic_mel_threshold:.6f}."
            )

        classify_button = st.button(
            "Run Live Lesion Classification",
            type="primary",
            use_container_width=True,
        )

    with results_column:
        st.subheader("Diagnostic Results")

        if classify_button and uploaded_file is None:
            st.error("Please upload a dermoscopic image on the left first.")
        elif classify_button and diagnostic_checkpoint is None:
            st.error(
                "No compatible model checkpoint was discovered. Set "
                "DIAGNOSTIC_MODEL_PATH or FL_MODEL_DIR."
            )
        elif classify_button and diagnostic_checkpoint is not None:
            try:
                image = Image.open(uploaded_file).convert("RGB")
                with st.spinner(
                    "Executing inference and the AKIEC/MEL cancer threshold rule..."
                ):
                    prediction, error = predict_image_safe(
                        checkpoint_path=diagnostic_checkpoint,
                        image=image,
                        akiec_threshold=float(diagnostic_akiec_threshold),
                        mel_threshold=float(diagnostic_mel_threshold),
                    )
                if error or prediction is None:
                    st.error(f"Inference failed: {error or 'Unknown error'}")
                else:
                    probability_map = prediction["probabilities"]
                    raw_predicted_class = prediction["raw_predicted_class"]
                    raw_predicted_probability = prediction[
                        "raw_predicted_probability"
                    ]
                    final_predicted_class = prediction[
                        "threshold_predicted_class"
                    ]
                    final_predicted_probability = prediction[
                        "threshold_predicted_probability"
                    ]
                    akiec_probability = prediction["akiec_probability"]
                    melanoma_probability = prediction["mel_probability"]

                    st.image(
                        image,
                        caption="Uploaded dermoscopic image",
                        use_container_width=True,
                    )
                    st.caption(
                        f"Model: {prediction['checkpoint_name']} | "
                        f"Branch: {prediction['checkpoint_type']} | "
                        f"Device: {prediction['device']}"
                    )

                    probability_1, probability_2, probability_3, probability_4 = (
                        st.columns(4)
                    )
                    probability_1.metric(
                        "Raw Prediction",
                        raw_predicted_class.upper(),
                        delta=f"{raw_predicted_probability * 100:.2f}% confidence",
                        delta_color="off",
                    )
                    probability_2.metric(
                        "Final Threshold Prediction",
                        final_predicted_class.upper(),
                        delta=(
                            "Override applied"
                            if prediction["prediction_overridden"]
                            else "No class change"
                        ),
                        delta_color="off",
                    )
                    probability_3.metric(
                        "AKIEC Probability",
                        f"{akiec_probability * 100:.2f}%",
                    )
                    probability_4.metric(
                        "MEL Probability",
                        f"{melanoma_probability * 100:.2f}%",
                    )

                    if prediction["cancer_threshold_reached"]:
                        trigger_labels = ", ".join(
                            label.upper()
                            for label in prediction["cancer_triggered_classes"]
                        )
                        st.error(
                            "Research Cancer-Risk Flag: AKIEC/MEL threshold reached"
                        )
                        st.markdown(
                            f"### Final Threshold-Adjusted Prediction: "
                            f"{final_predicted_class.upper()}"
                        )
                        st.markdown(
                            f"Raw prediction was **{raw_predicted_class.upper()}** "
                            f"({raw_predicted_probability * 100:.2f}%). Triggered "
                            f"threshold(s): **{trigger_labels}**. Because the override "
                            "compares AKIEC and MEL directly, the final class is "
                            f"**{final_predicted_class.upper()}**: AKIEC="
                            f"{akiec_probability * 100:.2f}% versus MEL="
                            f"{melanoma_probability * 100:.2f}%. Its displayed class "
                            f"probability is {final_predicted_probability * 100:.2f}%."
                        )
                    else:
                        st.success("Cancer-risk thresholds were not reached")
                        st.markdown(
                            f"Final prediction remains the raw prediction: "
                            f"**{final_predicted_class.upper()}** "
                            f"({final_predicted_probability * 100:.2f}%). AKIEC was "
                            f"{akiec_probability * 100:.2f}% and MEL was "
                            f"{melanoma_probability * 100:.2f}%, both below their "
                            "configured thresholds."
                        )

                    st.write("---")
                    st.write("Live Softmax Probability Distribution:")
                    chart_data = pd.DataFrame(
                        {
                            "Lesion Class": [
                                name.upper() for name in prediction["class_names"]
                            ],
                            "Confidence (%)": [
                                probability_map[name] * 100
                                for name in prediction["class_names"]
                            ],
                        }
                    ).set_index("Lesion Class")
                    st.bar_chart(chart_data)
            except Exception as exc:
                st.error(f"Inference failed: {exc}")
        else:
            st.info(
                "Upload a lesion image and adjust the AKIEC/MEL thresholds to run "
                "checkpoint-specific inference."
            )


# Preserve live telemetry without changing the page design.
if st.session_state.server_running:
    time.sleep(2)
    st.rerun()
