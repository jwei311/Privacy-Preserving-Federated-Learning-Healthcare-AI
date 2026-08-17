#!/bin/sh
set -e

echo "========================================"
echo " JW FYP - Clinic 3"
echo "========================================"

echo "[1/2] Starting Clinic 3 Flask backend..."
python /app/run_backend.py &

BACKEND_PID=$!

echo "Waiting for Clinic 3 backend..."
sleep 3

if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "[ERROR] Clinic 3 backend failed to start."
    exit 1
fi

echo "[2/2] Starting Clinic 3 Streamlit dashboard..."

exec python -m streamlit run /app/app.py \
    --server.address=0.0.0.0 \
    --server.port=8501 \
    --server.headless=true \
    --browser.gatherUsageStats=false