#!/usr/bin/env bash
set -euo pipefail

python -m mcp dev src/server.py "$@"
