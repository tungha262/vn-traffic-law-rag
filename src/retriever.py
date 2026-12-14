"""Hybrid Retriever implemented from scratch: BM25 + Dense (NumPy cosine) + RRF."""

from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from src.chunker import LegalChunk

RetrievalMode = Literal["bm25", "dense", "hybrid"]

# Light stopword set so legal terms, numbers, and vehicle categories are preserved
VI_STOPWORDS = {
    "là", "của", "và", "các", "những", "trong", "cho", "với", "tại", "từ",
    "đến", "về", "theo", "này", "đó", "khi", "thì", "mà", "để", "được",
    "có", "bị", "vào", "ra", "lên", "xuống", "hoặc", "như", "nhưng",
}

TOKEN_RE = re.compile(r"[0-9a-zàáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]+(?:[.,/][0-9a-z]+)*")


def tokenize_vi(text: str) -> List[str]:
    """Tokenize Vietnamese legal text while keeping diacritics and numeric thresholds (e.g., 0,25)."""
    tokens = TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in VI_STOPWORDS]


@dataclass
class RetrievedChunk:
    chunk: LegalChunk
    score: float
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None


class HybridRetriever:
    """Supports BM25-only, Dense-only (NumPy cosine), and Hybrid RRF retrieval."""

    def __init__(
        self,
        chunks: List[LegalChunk],
        cache_dir: Path = Path("cache"),
        embed_model: Optional[str] = None,
        rrf_k: int = 60,
        bm25_weight: float = 0.35,
        dense_weight: float = 1.0,
    ) -> None:
        self.chunks = chunks
        self.cache_dir = cache_dir
        self.embed_model = embed_model or os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

        # 1. Build BM25 index
        tokenized_corpus = [tokenize_vi(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

        # 2. Lazy-initialized Gemini client & dense matrix
        self._client = None
        self._embeddings: Optional[np.ndarray] = None
        self._embedding_norms: Optional[np.ndarray] = None

    def _get_genai_client(self):
        if self._client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "GEMINI_API_KEY is not set. Add it to .env or your environment variables."
                )
            from google import genai  # type: ignore

            self._client = genai.Client(api_key=api_key)
        return self._client

    def _corpus_fingerprint(self) -> str:
        hasher = hashlib.sha256()
        hasher.update(self.embed_model.encode("utf-8"))
        for c in self.chunks:
            hasher.update(c.chunk_id.encode("utf-8"))
            hasher.update(c.text.encode("utf-8"))
        return hasher.hexdigest()[:16]

    def _embed_texts(self, texts: List[str], batch_size: int = 25) -> np.ndarray:
        client = self._get_genai_client()
        vectors: List[List[float]] = []
        total = len(texts)

        for i in range(0, total, batch_size):
            batch = texts[i : i + batch_size]
            for attempt in range(8):
                try:
                    response = client.models.embed_content(
                        model=self.embed_model,
                        contents=batch,
                    )
                    for emb in response.embeddings:
                        vectors.append(list(emb.values))
                    break
                except Exception as exc:
                    if attempt == 7:
                        raise
                    err_str = str(exc)
                    m = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, re.I)
                    wait_sec = int(float(m.group(1))) + 3 if m else min(35, 5 * (attempt + 1))
                    print(f"[Embed {len(vectors)}/{total} | retry {attempt + 1}/7] Rate limit — waiting {wait_sec}s...")
                    time.sleep(wait_sec)

            if total > batch_size:
                if len(vectors) % 100 == 0 or len(vectors) == total:
                    print(f"  Embedded {len(vectors)}/{total} chunks...")
                if len(vectors) < total:
                    time.sleep(1.0)

        return np.asarray(vectors, dtype=np.float32)

    def ensure_dense_index(self) -> None:
        """Load cached embeddings from disk or compute and cache them."""
        if self._embeddings is not None:
            return

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.cache_dir / f"embeddings_{self._corpus_fingerprint()}.npy"

        if cache_path.exists():
            matrix = np.load(cache_path)
            if matrix.shape[0] == len(self.chunks):
                self._embeddings = matrix
                self._embedding_norms = np.linalg.norm(matrix, axis=1) + 1e-10
                return

        print(f"Computing Gemini embeddings for {len(self.chunks)} chunks (cached to {cache_path})...")
        matrix = self._embed_texts([c.text for c in self.chunks])
        if matrix.shape[0] != len(self.chunks):
            raise ValueError(
                f"Embedding count mismatch: got {matrix.shape[0]} vectors for {len(self.chunks)} chunks "
                f"(model={self.embed_model})."
            )
        np.save(cache_path, matrix)
        self._embeddings = matrix
        self._embedding_norms = np.linalg.norm(matrix, axis=1) + 1e-10

    def _bm25_scores(self, query: str) -> np.ndarray:
        tokens = tokenize_vi(query)
        return np.asarray(self._bm25.get_scores(tokens), dtype=np.float32)

    def _dense_scores(self, query: str) -> np.ndarray:
        self.ensure_dense_index()
        assert self._embeddings is not None and self._embedding_norms is not None
        q_vec = self._embed_texts([query], batch_size=1)[0]
        q_norm = float(np.linalg.norm(q_vec)) + 1e-10
        # Cosine similarity implemented directly in NumPy
        return (self._embeddings @ q_vec) / (self._embedding_norms * q_norm)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        candidate_pool: int = 25,
    ) -> List[RetrievedChunk]:
        if mode == "bm25":
            scores = self._bm25_scores(query)
            top_idx = np.argsort(-scores)[:top_k]
            return [
                RetrievedChunk(chunk=self.chunks[int(i)], score=float(scores[int(i)]), bm25_rank=rank)
                for rank, i in enumerate(top_idx, start=1)
            ]

        if mode == "dense":
            scores = self._dense_scores(query)
            top_idx = np.argsort(-scores)[:top_k]
            return [
                RetrievedChunk(chunk=self.chunks[int(i)], score=float(scores[int(i)]), dense_rank=rank)
                for rank, i in enumerate(top_idx, start=1)
            ]

        if mode == "hybrid":
            bm25_scores = self._bm25_scores(query)
            dense_scores = self._dense_scores(query)

            bm25_order = np.argsort(-bm25_scores)[:candidate_pool]
            dense_order = np.argsort(-dense_scores)[:candidate_pool]

            bm25_ranks: Dict[int, int] = {int(idx): rank for rank, idx in enumerate(bm25_order, start=1)}
            dense_ranks: Dict[int, int] = {int(idx): rank for rank, idx in enumerate(dense_order, start=1)}

            rrf_scores: Dict[int, float] = {}
            all_candidates = set(bm25_ranks.keys()) | set(dense_ranks.keys())
            for idx in all_candidates:
                score = 0.0
                if idx in bm25_ranks:
                    score += self.bm25_weight / (self.rrf_k + bm25_ranks[idx])
                if idx in dense_ranks:
                    score += self.dense_weight / (self.rrf_k + dense_ranks[idx])
                rrf_scores[idx] = score

            ranked: List[Tuple[int, float]] = sorted(
                rrf_scores.items(), key=lambda x: x[1], reverse=True
            )[:top_k]

            return [
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=score,
                    bm25_rank=bm25_ranks.get(idx),
                    dense_rank=dense_ranks.get(idx),
                )
                for idx, score in ranked
            ]

        raise ValueError(f"Unsupported retrieval mode: {mode}")
