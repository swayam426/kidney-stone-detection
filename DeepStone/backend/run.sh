#!/usr/bin/env bash
# Start the DeepStone API from the backend/ directory.
set -e
cd "$(dirname "$0")"
export PYTHONPATH="$(cd .. && pwd)/src:${PYTHONPATH}"
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
