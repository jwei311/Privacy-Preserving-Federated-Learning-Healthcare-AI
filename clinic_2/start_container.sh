#!/bin/sh
set -e

echo "========================================"
echo " JW FYP - Clinic 2"
echo "========================================"

echo "[1/2] Starting Clinic 2 Flask backend..."
python /app/run_backend.py &

BACKEND_PID=$!

echo "Waiting for Clinic 2 backend..."
sleep 3

if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "[ERROR] Clinic 2 backend failed to start."
    exit 1
fi

echo "[2/2] Starting Clinic 2 Streamlit dashboard..."

exec python -m streamlit run /app/app.py \
    --server.address=0.0.0.0 \
    --server.port=8501 \
    --server.headless=true \
    --browser.gatherUsageStats=false