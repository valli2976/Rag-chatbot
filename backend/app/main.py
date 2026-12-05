"""
RAG Chatbot for Documents
Upload PDFs → ask questions → get answers with citations.
"""

import os
import uuid
import json
from pathlib import Path
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from .rag import RAGPipeline

load_dotenv()

# Global pipeline (simple single-user / demo mode)
rag: Optional[RAGPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag
    # Initialize RAG pipeline on startup
    rag = RAGPipeline(
        embedding_model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        llm_model=os.getenv("LLM_MODEL", "llama-3.1-8b-instant"),
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )
    yield
    # Cleanup if needed
    rag = None


app = FastAPI(
    title="RAG Chatbot for Documents",
    description="Upload PDFs and ask questions with source citations. Built with FastAPI + FAISS + Groq.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For local demo; tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    page: Optional[int] = None
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]
    question: str


class UploadResponse(BaseModel):
    message: str
    document_id: str
    filename: str
    num_chunks: int
    num_pages: int


class HealthResponse(BaseModel):
    status: str
    documents_loaded: int
    embedding_model: str
    llm_model: str
    has_api_key: bool


@app.get("/health", response_model=HealthResponse)
async def health():
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    return HealthResponse(
        status="ok",
        documents_loaded=rag.num_documents,
        embedding_model=rag.embedding_model_name,
        llm_model=rag.llm_model,
        has_api_key=bool(rag.groq_api_key),
    )


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Limit size roughly (50 MB)
    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 50MB)")

    try:
        result = rag.ingest_pdf(content, filename=file.filename)
        return UploadResponse(
            message="Document processed successfully",
            document_id=result["document_id"],
            filename=file.filename,
            num_chunks=result["num_chunks"],
            num_pages=result["num_pages"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    if rag.num_documents == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Please upload a PDF first.",
        )

    if not rag.groq_api_key:
        raise HTTPException(
            status_code=400,
            detail="GROQ_API_KEY is not set. Get a free key at https://console.groq.com and set it in .env",
        )

    try:
        result = rag.query(request.question, top_k=request.top_k)
        return QueryResponse(
            answer=result["answer"],
            sources=[Source(**s) for s in result["sources"]],
            question=request.question,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.delete("/documents")
async def clear_documents():
    """Clear all loaded documents (for demo reset)."""
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    rag.clear()
    return {"message": "All documents cleared"}


@app.get("/")
async def root():
    return {
        "message": "RAG Chatbot API is running",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "POST /upload": "Upload a PDF",
            "POST /query": "Ask a question",
            "DELETE /documents": "Clear all documents",
        },
    }
