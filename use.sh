#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
  echo "Missing .venv. Run ./install.sh first." >&2
  exit 1
fi

exec .venv/bin/python leanvoice.py "$@"
