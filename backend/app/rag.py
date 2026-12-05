"""
Core RAG pipeline: PDF → chunks → embeddings (FAISS) → retrieve → LLM answer with citations.
"""

import os
import uuid
import io
import re
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

import numpy as np
import faiss
from pypdf import PdfReader
from groq import Groq
from transformers import AutoTokenizer, AutoModel
import torch


class EmbeddingModel:
    """Lightweight embedding using sentence-transformers/all-MiniLM-L6-v2 via transformers."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading embedding model '{model_name}' on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.dimension = self.model.config.hidden_size  # 384 for MiniLM
        print(f"Embedding model ready (dim={self.dimension})")

    def _mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0]
        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        )
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
            input_mask_expanded.sum(1), min=1e-9
        )

    def embed(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.array([])
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.no_grad():
                outputs = self.model(**encoded)
            embeddings = self._mean_pooling(outputs, encoded["attention_mask"])
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            all_embeddings.append(embeddings.cpu().numpy())
        return np.vstack(all_embeddings)


class RAGPipeline:
    def __init__(
        self,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str = "llama-3.1-8b-instant",
        groq_api_key: Optional[str] = None,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
    ):
        self.embedding_model_name = embedding_model_name
        self.llm_model = llm_model
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.embedder = EmbeddingModel(embedding_model_name)
        self.dimension = self.embedder.dimension

        # FAISS index (L2 / cosine via normalized vectors)
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product on normalized = cosine
        self.chunks: List[Dict[str, Any]] = []  # metadata for each vector
        self.documents: Dict[str, Dict] = {}  # doc_id -> info

        self.client = Groq(api_key=self.groq_api_key) if self.groq_api_key else None

    @property
    def num_documents(self) -> int:
        return len(self.documents)

    def clear(self):
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks = []
        self.documents = {}

    def _extract_text_from_pdf(self, content: bytes) -> List[Dict[str, Any]]:
        """Return list of {page: int, text: str}"""
        reader = PdfReader(io.BytesIO(content))
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                pages.append({"page": i + 1, "text": text})
        return pages

    def _chunk_text(self, text: str, page: int, doc_id: str, filename: str) -> List[Dict]:
        """Simple overlapping character-based chunker."""
        chunks = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "id": str(uuid.uuid4()),
                        "text": chunk_text,
                        "page": page,
                        "doc_id": doc_id,
                        "filename": filename,
                    }
                )
            if end >= text_len:
                break
            start = end - self.chunk_overlap
        return chunks

    def ingest_pdf(self, content: bytes, filename: str) -> Dict[str, Any]:
        doc_id = str(uuid.uuid4())
        pages = self._extract_text_from_pdf(content)
        if not pages:
            raise ValueError("No extractable text found in the PDF")

        all_new_chunks = []
        for page_data in pages:
            page_chunks = self._chunk_text(
                page_data["text"], page_data["page"], doc_id, filename
            )
            all_new_chunks.extend(page_chunks)

        if not all_new_chunks:
            raise ValueError("Could not create any chunks from the PDF")

        # Embed
        texts = [c["text"] for c in all_new_chunks]
        embeddings = self.embedder.embed(texts)

        # Add to FAISS
        self.index.add(embeddings.astype("float32"))
        self.chunks.extend(all_new_chunks)

        self.documents[doc_id] = {
            "filename": filename,
            "num_pages": len(pages),
            "num_chunks": len(all_new_chunks),
        }

        return {
            "document_id": doc_id,
            "num_chunks": len(all_new_chunks),
            "num_pages": len(pages),
        }

    def _retrieve(self, query: str, top_k: int = 4) -> List[Tuple[Dict, float]]:
        if self.index.ntotal == 0:
            return []
        q_emb = self.embedder.embed([query]).astype("float32")
        scores, indices = self.index.search(q_emb, min(top_k, self.index.ntotal))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def _build_prompt(self, question: str, contexts: List[Tuple[Dict, float]]) -> str:
        context_str = ""
        for i, (chunk, score) in enumerate(contexts, 1):
            context_str += (
                f"[Source {i} | Page {chunk['page']} | File: {chunk['filename']}]\n"
                f"{chunk['text']}\n\n"
            )

        prompt = f"""You are a helpful assistant that answers questions based ONLY on the provided document excerpts.
If the answer cannot be found in the sources, say "I could not find that information in the uploaded documents."
Always cite the sources you used by referring to them as [Source N].

SOURCES:
{context_str}

QUESTION: {question}

ANSWER (with citations like [Source 1], [Source 2]):"""
        return prompt

    def query(self, question: str, top_k: int = 4) -> Dict[str, Any]:
        retrieved = self._retrieve(question, top_k=top_k)
        if not retrieved:
            return {
                "answer": "No relevant information found in the uploaded documents.",
                "sources": [],
            }

        prompt = self._build_prompt(question, retrieved)

        if not self.client:
            # Fallback demo answer if no API key (still shows retrieval)
            answer = (
                "⚠️ GROQ_API_KEY is not configured. Here are the most relevant excerpts I found:\n\n"
                + "\n\n".join(
                    f"**[Source {i} – Page {c['page']}]**\n{c['text'][:400]}..."
                    for i, (c, _) in enumerate(retrieved, 1)
                )
            )
        else:
            completion = self.client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You answer questions strictly from the provided sources and always cite them.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1024,
            )
            answer = completion.choices[0].message.content.strip()

        sources = [
            {
                "page": chunk["page"],
                "text": chunk["text"][:500] + ("..." if len(chunk["text"]) > 500 else ""),
                "score": round(score, 4),
            }
            for chunk, score in retrieved
        ]

        return {"answer": answer, "sources": sources}
