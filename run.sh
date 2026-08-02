#!/usr/bin/env bash
set -euo pipefail

python code/evaluation/main.py
python code/evaluation/validate_output.py
