#!/bin/bash
# Simple launcher for the RAG backend
cd "$(dirname "$0")"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
