#!/bin/bash
# WeTalk demo stopper — run this from ANY fresh terminal window:
#   bash stop_demo.sh
# It kills the camera client and the backend server, so the camera
# light goes off. (Do NOT run it in the terminal where the demo is
# running — that window is busy. Open a new one with Cmd+N first.)
pkill -9 -f "live_client.py" 2>/dev/null || true
pkill -f "uvicorn backend.app:app" 2>/dev/null || true
sleep 1
if pgrep -f "live_client.py" >/dev/null 2>&1; then
  echo "Camera client is STILL running — close the camera window, then run this again."
else
  echo "Demo stopped. Camera should be off now."
fi
