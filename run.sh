#!/usr/bin/env bash
# One-command local start (macOS / Linux). Creates a virtualenv on first run.
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
[ -f .env ] || cp .env.example .env
streamlit run app.py
