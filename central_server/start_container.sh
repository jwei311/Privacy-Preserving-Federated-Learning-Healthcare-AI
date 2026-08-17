#!/bin/sh
set -e

echo "========================================"
echo " JW FYP - Central Server"
echo "========================================"

echo "[1/2] Starting Flask backend on port 5000..."
python /app/run_backend.py &

BACKEND_PID=$!

echo "Waiting for Flask backend..."
sleep 3

# Verify backend process did not immediately crash
if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "ERROR: Flask backend failed to start."
    exit 1
fi

echo "[2/2] Starting Streamlit dashboard on port 8501..."

exec streamlit run /app/app.py \
    --server.address=0.0.0.0 \
    --server.port=8501 \
    --server.headless=true