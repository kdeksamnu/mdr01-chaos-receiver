#!/usr/bin/env zsh
# One-shot macOS (Apple Silicon) bootstrap script for MDR-01 Chaos Receiver.
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
PROJECT_ROOT="${SCRIPT_DIR:h}"

cd "$PROJECT_ROOT"
echo "[mdr01] Working directory: $(pwd)"

# Prefer Python 3.13 or 3.11 if installed via Homebrew, else fall back to python3.
PYTHON_BIN=""
for candidate in /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "$candidate")"
    break
  fi
done

if [[ -z "$PYTHON_BIN" ]]; then
  echo "[mdr01] ERROR: Python 3 interpreter not found." >&2
  exit 1
fi

echo "[mdr01] Using Python: $PYTHON_BIN ($($PYTHON_BIN --version))"

if [[ ! -d ".venv" ]]; then
  echo "[mdr01] Creating virtual environment at .venv"
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if [[ ! -f ".env" && -f ".env.example" ]]; then
  cp .env.example .env
  echo "[mdr01] Seeded .env from .env.example (MODE=SYNTHETIC, GAIN_DB=29.7)"
fi

echo "[mdr01] Running verification test suite..."
python -m pytest -v

echo "[mdr01] Bootstrap complete. Start gateway with:"
echo "  source .venv/bin/activate && uvicorn core.gateway.app:app --host 127.0.0.1 --port 8765"
echo "[mdr01] To install as a launchd agent, edit WorkingDirectory & python path in ops/com.dallmier.mdr01.plist"
echo "  and copy to ~/Library/LaunchAgents/com.dallmier.mdr01.plist"
