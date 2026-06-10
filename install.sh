#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

echo "LeanVoice is ready."
echo "Run: ./use.sh -i input.wav"
