"""Interactive CLI demo for Vietnamese Traffic Law QA — Hybrid RAG."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline import TrafficLawRAG
from src.retriever import RetrievalMode


def main() -> None:
    parser = argparse.ArgumentParser(description="Vietnamese Traffic Law Hybrid RAG CLI")
    parser.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    mode: RetrievalMode = args.mode
    print("Loading Vietnamese Traffic Law Hybrid RAG...")
    rag = TrafficLawRAG(data_dir=Path("data"), cache_dir=Path("cache"))
    print(f"Ready! Loaded {len(rag.chunks)} legal chunks | Mode: {mode} | Top-K: {args.top_k}")
    print("Type your question in Vietnamese (or 'exit' to quit, '/mode hybrid|bm25|dense' to switch).\n")

    while True:
        try:
            query = input("Câu hỏi > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            break
        if query.startswith("/mode "):
            new_mode = query.split(maxsplit=1)[1].strip()
            if new_mode in {"hybrid", "bm25", "dense"}:
                mode = new_mode  # type: ignore[assignment]
                print(f"Switched retrieval mode to: {mode}\n")
            else:
                print("Invalid mode. Choose: hybrid, bm25, dense.\n")
            continue

        resp = rag.ask(query, top_k=args.top_k, mode=mode)
        print(f"\n[Trả lời | {resp.mode} | retrieval={resp.retrieval_sec:.2f}s, gen={resp.generation_sec:.2f}s]")
        print(resp.answer)
        print("\n[Top nguồn trích xuất]")
        for i, item in enumerate(resp.retrieved[:3], start=1):
            print(f"  {i}. {item.chunk.citation()} (score={item.score:.4f})")
        print("-" * 72 + "\n")


if __name__ == "__main__":
    main()
