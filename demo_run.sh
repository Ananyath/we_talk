#!/bin/bash
# WeTalk demo runner — run this in the "We Talk" folder on your Mac:
#   bash demo_run.sh
# Browser-only: starts the backend, opens the website, and waits.
# No external camera window — use Camera on / Start signing in the browser.
# Stop: press Camera off in the browser, then Ctrl+C here. The backend stops too.
# (live_client.py is backup only — do not run it during the presentation.)
cd "$(dirname "$0")"

# 1. Pick the venv python explicitly (never a bare `uvicorn` from PATH,
#    which can be a system uvicorn with no fastapi — the 2026-11-13 failure).
if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
elif [ -x ".venv/bin/python3" ]; then
  PY=".venv/bin/python3"
else
  PY="python3"
fi
echo "Using python: $PY ($("$PY" --version 2>&1))"

# 2. Check the pieces the demo needs (live_client.py is NOT needed any more).
for f in models/gru_model.keras pose_landmarker_lite.task hand_landmarker.task backend/app.py; do
  if [ ! -f "$f" ]; then
    echo "MISSING: $f"
    echo "Put gru_model.keras in models/ first (download it from Colab if needed)."
    exit 1
  fi
done

# 3. Guard against the old app.py — it has no in-browser signing.
#    (On 2026-11-13 the Desktop copy returned grep 0 for predict_frames.)
if ! grep -q "predict_frames" backend/app.py; then
  echo "OLD backend/app.py — it has no in-browser signing."
  echo "Download the new one, then run this again:"
  echo 'curl -o backend/app.py "https://muse.ai/files/1299146316624290/972118348913635/ggu2m9ljyhqp4gwr37ph4yfy/app.py"'
  exit 1
fi

# 4. Install backend deps into the same python if they are missing.
if ! "$PY" -c "import fastapi, uvicorn" >/dev/null 2>&1; then
  echo "Installing fastapi + uvicorn into the venv (usually under a minute)..."
  "$PY" -m pip install fastapi uvicorn
fi

# 4b. Fingerspelling needs torch + timm (word signs work without them).
if ! "$PY" -c "import torch, timm" >/dev/null 2>&1; then
  echo "NOTE: torch/timm not installed — Fingerspelling mode will not work."
  echo "To enable it, run once: $PY -m pip install torch timm"
fi

# 5. Stop any leftover demo from an earlier run, so nothing stays on the camera.
#    This is the fix for the double-camera problem: live_client.py,
#    record_signs.py, record_new_signs.py and collect_live.py all open
#    their OWN separate Mac camera window (OpenCV). If any of them is
#    still running, the Mac camera and the website camera open together
#    and fight over the same webcam. Kill them all here, so ONLY the
#    website camera (in the browser) opens.
pkill -f "uvicorn backend.app:app" 2>/dev/null || true
pkill -f "live_client.py" 2>/dev/null || true
pkill -f "record_signs.py" 2>/dev/null || true
pkill -f "record_new_signs.py" 2>/dev/null || true
pkill -f "collect_live.py" 2>/dev/null || true
pkill -f "extract_285.py" 2>/dev/null || true
sleep 1

# 6. Start the backend in the background.
"$PY" -m uvicorn backend.app:app --port 8000 &
BACKEND_PID=$!

# Whatever way this script ends (Ctrl+C, closing the window),
# kill the backend, so nothing is left running.
cleanup() {
  kill $BACKEND_PID 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 7. Wait until /health answers.
echo "Starting backend..."
UP=0
for i in $(seq 1 30); do
  if curl -s http://127.0.0.1:8000/health >/dev/null 2>&1; then
    UP=1
    break
  fi
  sleep 1
done
if [ "$UP" != "1" ]; then
  echo "Backend did not start in 30 seconds — send me the last lines of this terminal."
  exit 1
fi
echo "Backend is up: http://127.0.0.1:8000/"

# 8. Open the website in the browser automatically.
open http://127.0.0.1:8000/ 2>/dev/null || true

echo ""
echo "In the browser: DEMO -> Camera on -> Start signing -> sign Hello for about 1 second."
echo "To stop: Camera off in the browser, then Ctrl+C here."
echo "Only the website camera will open now - no separate Mac camera window."
echo "Do NOT run live_client.py - that is the old separate camera window."
wait $BACKEND_PID
