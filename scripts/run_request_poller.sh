#!/usr/bin/env bash
# Single-instance cron wrapper for the piano-cover request queue poller.
# Pause polling anytime with:   touch ~/.config/piano-cover/poller.pause
# Resume polling anytime with:  rm -f ~/.config/piano-cover/poller.pause
set -euo pipefail

export HOME="${HOME:-/home/zhen}"
PAUSE_FILE="${HOME}/.config/piano-cover/poller.pause"
if [[ -f "$PAUSE_FILE" ]]; then
  exit 0
fi

export PATH="/home/zhen/.local/bin:/home/zhen/.local/share/pi-node/current/bin:/home/zhen/anaconda3/envs/piano-cover/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

REPO_DIR="/home/zhen/Documents/piano-cover"
PY_BIN="/home/zhen/anaconda3/envs/piano-cover/bin/python"
MODE="${PIANO_COVER_POLLER_MODE:-agy}"

cd "$REPO_DIR"
exec "$PY_BIN" "$REPO_DIR/scripts/request_daemon.py" --once --mode "$MODE"
