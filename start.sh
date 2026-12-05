#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "→ Starting RAG Chatbot backend on http://localhost:8000"
echo "  (Open frontend/index.html in your browser after the server starts)"
echo ""

if [ ! -f .env ]; then
  echo "⚠️  No .env file found. Copy .env.example and add your GROQ_API_KEY for full answers."
  echo ""
fi

export PYTHONPATH="${PYTHONPATH}:$(pwd)/backend"
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
