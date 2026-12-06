#!/usr/bin/env bash
set -euo pipefail

# Simple installer script for Unix-like shells
python -m pip install --upgrade pip
pip install -r requirements.txt
