#!/usr/bin/env bash
# SCEE launcher
#   ./run.sh           start the server
#   ./run.sh seed      reset and reseed the demo data first
#   ./run.sh test      run the test suite
set -euo pipefail
cd "$(dirname "$0")"

[ -f .env ] || { cp .env.example .env; echo "Created .env from .env.example"; }

PORT="${PORT:-8000}"

# Use the project virtualenv if present; the system Python has no dependencies.
PY=python
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; elif [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; fi

case "${1:-serve}" in
  test) exec "$PY" -m pytest ;;
  seed) rm -f scee.db scee.db-wal scee.db-shm; "$PY" -m scee.data.seed ;;
esac

echo
echo "  SCEE starting on http://127.0.0.1:${PORT}"
echo "  Sign in: student01@niu.edu.in / akarshit@niu.edu.in / admin@niu.edu.in"
echo "  Password: scee12345"
echo
exec "$PY" -m uvicorn scee.main:app --host 127.0.0.1 --port "${PORT}" --reload
