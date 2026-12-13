"""End-to-end Vietnamese Traffic Law Hybrid RAG pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

from dotenv import load_dotenv

from src.chunker import LegalChunk, load_corpus_chunks
from src.generator import GroundedGenerator
from src.retriever import HybridRetriever, RetrievalMode, RetrievedChunk


@dataclass
class RAGResponse:
    question: str
    answer: str
    retrieved: List[RetrievedChunk]
    mode: RetrievalMode
    retrieval_sec: float
    generation_sec: float

    @property
    def total_sec(self) -> float:
        return self.retrieval_sec + self.generation_sec


class TrafficLawRAG:
    def __init__(self, data_dir: Path = Path("data"), cache_dir: Path = Path("cache")) -> None:
        load_dotenv()
        self.chunks: List[LegalChunk] = load_corpus_chunks(data_dir)
        self.retriever = HybridRetriever(self.chunks, cache_dir=cache_dir)
        self.generator = GroundedGenerator()

    def ask(
        self,
        question: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
    ) -> RAGResponse:
        t0 = time.perf_counter()
        retrieved = self.retriever.retrieve(question, top_k=top_k, mode=mode)
        t1 = time.perf_counter()
        answer = self.generator.generate(question, retrieved)
        t2 = time.perf_counter()

        return RAGResponse(
            question=question,
            answer=answer,
            retrieved=retrieved,
            mode=mode,
            retrieval_sec=t1 - t0,
            generation_sec=t2 - t1,
        )
