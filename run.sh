#!/usr/bin/env bash
# Start the VR180Conv GUI (Linux). Extra arguments are passed to app.py.
set -euo pipefail
ROOT="$(dirname "$(readlink -f "$0")")"
exec "$ROOT/.venv/bin/python" "$ROOT/app.py" "$@"
