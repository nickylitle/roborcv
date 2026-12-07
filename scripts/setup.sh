#!/usr/bin/env bash
# One-time setup on macOS or Linux. From the repo folder run:  bash scripts/setup.sh
# It makes a virtual environment in .venv, installs roborcv there with its test tools, and runs the tests.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
echo "Ready. Run roborcv as .venv/bin/roborcv, or activate the environment with: source .venv/bin/activate"
