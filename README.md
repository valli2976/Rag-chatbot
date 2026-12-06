# RAG Chatbot for Documents

Upload PDFs → ask questions → get answers **with source citations**.

A full-stack RAG chatbot that lets you upload PDFs and ask questions, with answers backed by cited sources from the document.

**Live demo:** https://rag-chatbot-frontend-coral-chi.vercel.app

![RAG Chatbot screenshot](screenshott.png)

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688)
![License](https://img.shields.io/badge/License-MIT-green)

## Why this project stands out

- **Real RAG pipeline**: PDF → chunking → embeddings → vector search → LLM answer with citations
- **Source citations**: Every answer references the exact pages/excerpts used
- **Free-tier friendly**: Uses Groq (free, fast open models) + local embeddings
- **Clean architecture**: FastAPI backend + modern HTML/JS frontend (no heavy frontend build required)
- **Production-ready touches**: CORS, health checks, size limits, clear error messages

## Tech Stack

| Layer        | Technology                                      |
|--------------|-------------------------------------------------|
| Backend      | FastAPI, Uvicorn                                |
| PDF parsing  | pypdf                                           |
| Embeddings   | `sentence-transformers/all-MiniLM-L6-v2` (via Transformers) |
| Vector store | FAISS (IndexFlatIP – cosine similarity)         |
| LLM          | Groq API (`openai/gpt-oss-20b` by default)    |
| Frontend     | Vanilla HTML + Tailwind CSS (CDN)               |

## Quick Start

### 1. Clone & setup

```bash
git clone https://github.com/valli2976/Rag-chatbot.git
cd Rag-chatbot

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get a free Groq API key

1. Go to [https://console.groq.com](https://console.groq.com) and create an account
2. Create an API key
3. Copy `.env.example` → `.env` and paste your key:

```bash
cp .env.example .env
# edit .env and set GROQ_API_KEY=gsk_...
```

> Without a key the app still works for **retrieval** (you see the relevant chunks). Full natural-language answers require the key.

### 3. Run the backend

```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs: http://localhost:8000/docs

### 4. Open the frontend

Open `frontend/index.html` in your browser (double-click it)  
(or serve it with any static server):

```bash
# optional – from project root
npx serve frontend -p 3000
```

Then open http://localhost:3000

### 5. Use it

1. Drop a PDF into the upload zone
2. Wait for “X pages · Y chunks”
3. Ask questions like:
   - “What is the main conclusion of the paper?”
   - “Summarize section 3”
   - “What metrics were reported?”

## Project Structure

```
Rag-chatbot/
├── backend/
│   └── app/
│       ├── __init__.py
│       ├── main.py          # FastAPI routes
│       └── rag.py           # Core RAG pipeline
├── frontend/
│   └── index.html           # Single-page UI
├── data/                    # (gitignored) runtime data
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## API Endpoints

| Method | Path          | Description                     |
|--------|---------------|---------------------------------|
| GET    | `/health`     | Status + loaded document count  |
| POST   | `/upload`     | Upload a PDF (multipart)        |
| POST   | `/query`      | Ask a question                  |
| DELETE | `/documents`  | Clear all loaded documents      |

Example query:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?", "top_k": 4}'
```

## How the RAG pipeline works

1. **Ingest** – PDF text is extracted page-by-page
2. **Chunk** – Overlapping character chunks (~600 chars, 100 overlap)
3. **Embed** – Each chunk is turned into a 384-dim vector (MiniLM)
4. **Index** – Vectors go into a FAISS IndexFlatIP (cosine via L2-normalized vectors)
5. **Retrieve** – Query is embedded → top-k most similar chunks
6. **Generate** – Chunks + question are sent to Groq (GPT-OSS); the model is instructed to answer *only* from the sources and to cite them

## Making it even stronger (ideas for your portfolio)

- [ ] Persist the FAISS index + metadata to disk
- [ ] Multi-document support with document selector
- [ ] Simple evaluation notebook (retrieval precision / answer faithfulness)
- [ ] Stream the LLM response (SSE)
- [ ] Add a “Sources” side panel that highlights the exact text
- [ ] Docker Compose one-command launch
- [ ] Deploy backend to Railway / Render and frontend to Vercel

## Troubleshooting

**“GROQ_API_KEY is not set”**  
→ Create a free key at console.groq.com and put it in `.env`

**Embedding model download is slow**  
→ First run downloads ~90 MB from Hugging Face. Subsequent runs use the cache.

**PDF has no text**  
→ Scanned/image-only PDFs need OCR (not included). Use text-based PDFs.

**CORS errors**  
→ Backend already allows all origins for local demo. If you deploy, restrict `allow_origins`.

## License

MIT – feel free to use this as a starting point for your own projects.

---
Built to demonstrate practical LLM engineering with RAG.
