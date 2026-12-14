"""Quantitative benchmark comparing BM25, Dense (NumPy), and Hybrid RRF retrieval.

Usage:
    python evaluate.py               # Retrieval-only benchmark (fast, low API usage)
    python evaluate.py --with-llm    # Retrieval + end-to-end grounded generation benchmark
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

from src.chunker import load_corpus_chunks
from src.generator import GroundedGenerator, REFUSAL_PHRASE
from src.retriever import HybridRetriever, RetrievalMode, RetrievedChunk


def is_hit(item: RetrievedChunk, expected_source: str, expected_articles: List[str]) -> bool:
    return item.chunk.source_id == expected_source and item.chunk.article_num in expected_articles


def compute_retrieval_metrics(
    retrieved: List[RetrievedChunk],
    expected_source: str,
    expected_articles: List[str],
) -> Dict[str, float]:
    hits = [1 if is_hit(r, expected_source, expected_articles) else 0 for r in retrieved]

    recall_at_3 = 1.0 if any(hits[:3]) else 0.0
    recall_at_5 = 1.0 if any(hits[:5]) else 0.0

    # MRR@5
    mrr_at_5 = 0.0
    for rank, h in enumerate(hits[:5], start=1):
        if h:
            mrr_at_5 = 1.0 / rank
            break

    # Binary NDCG@5 (IDCG = 1.0 for single relevant target article)
    dcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(hits[:5], start=1))
    ideal_hits = sorted(hits[:5], reverse=True)
    idcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(ideal_hits, start=1))
    ndcg_at_5 = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "recall@3": recall_at_3,
        "recall@5": recall_at_5,
        "mrr@5": mrr_at_5,
        "ndcg@5": ndcg_at_5,
    }


def run_benchmark(data_dir: Path, eval_path: Path, with_llm: bool = False) -> None:
    load_dotenv()
    chunks = load_corpus_chunks(data_dir)
    print(f"Loaded {len(chunks)} legal chunks from '{data_dir}'.")

    with eval_path.open("r", encoding="utf-8") as f:
        questions: List[Dict[str, Any]] = json.load(f)

    in_scope = [q for q in questions if not q["expected_refusal"]]
    out_of_scope = [q for q in questions if q["expected_refusal"]]
    print(f"Evaluation set: {len(questions)} questions ({len(in_scope)} in-scope, {len(out_of_scope)} out-of-scope).\n")

    retriever = HybridRetriever(chunks)
    modes: List[RetrievalMode] = ["bm25", "dense", "hybrid"]

    summary: Dict[str, Dict[str, float]] = {}
    misses_by_mode: Dict[str, List[Dict[str, Any]]] = {}

    for mode in modes:
        metrics_acc = {"recall@3": 0.0, "recall@5": 0.0, "mrr@5": 0.0, "ndcg@5": 0.0}
        misses: List[Dict[str, Any]] = []
        t0 = time.perf_counter()

        for q in in_scope:
            retrieved = retriever.retrieve(q["question"], top_k=5, mode=mode)
            m = compute_retrieval_metrics(retrieved, q["expected_source"], q["expected_articles"])
            for k in metrics_acc:
                metrics_acc[k] += m[k]

            if m["recall@3"] == 0.0:
                misses.append(
                    {
                        "id": q["id"],
                        "question": q["question"],
                        "expected": f"{q['expected_source']} Điều {q['expected_articles']}",
                        "top3_got": [r.chunk.citation() for r in retrieved[:3]],
                    }
                )

        elapsed = time.perf_counter() - t0
        n = max(len(in_scope), 1)
        summary[mode] = {
            "recall@3": round(metrics_acc["recall@3"] / n, 4),
            "recall@5": round(metrics_acc["recall@5"] / n, 4),
            "mrr@5": round(metrics_acc["mrr@5"] / n, 4),
            "ndcg@5": round(metrics_acc["ndcg@5"] / n, 4),
            "avg_retrieval_ms": round((elapsed / n) * 1000, 1),
        }
        misses_by_mode[mode] = misses

    print("=== RETRIEVAL BENCHMARK (In-scope questions) ===")
    print(f"{'Mode':<10} {'Recall@3':>10} {'Recall@5':>10} {'MRR@5':>10} {'NDCG@5':>10} {'Latency(ms)':>13}")
    print("-" * 68)
    for mode in modes:
        s = summary[mode]
        print(
            f"{mode:<10} {s['recall@3']*100:>9.1f}% {s['recall@5']*100:>9.1f}% "
            f"{s['mrr@5']:>10.3f} {s['ndcg@5']:>10.3f} {s['avg_retrieval_ms']:>12.1f}"
        )

    llm_report: Dict[str, Any] = {}
    if with_llm:
        print("\n=== END-TO-END GENERATION BENCHMARK (Hybrid RRF + Gemini) ===")
        generator = GroundedGenerator()
        qa_logs: List[Dict[str, Any]] = []
        refusal_correct = 0
        cited_count = 0
        latencies: List[float] = []

        for q in questions:
            t0 = time.perf_counter()
            retrieved = retriever.retrieve(q["question"], top_k=5, mode="hybrid")
            answer = generator.generate(q["question"], retrieved)
            dt = time.perf_counter() - t0
            latencies.append(dt)

            refused = REFUSAL_PHRASE.lower() in answer.lower()
            has_citation = ("điều" in answer.lower()) and ("[" in answer and "]" in answer)

            if q["expected_refusal"]:
                if refused:
                    refusal_correct += 1
            else:
                if has_citation and not refused:
                    cited_count += 1

            qa_logs.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "expected_refusal": q["expected_refusal"],
                    "refused": refused,
                    "has_citation": has_citation,
                    "latency_sec": round(dt, 2),
                    "top3_sources": [r.chunk.citation() for r in retrieved[:3]],
                    "answer": answer,
                }
            )
            print(f"[{q['id']}] {dt:.2f}s | refused={refused} | cited={has_citation}")

        sorted_lat = sorted(latencies)
        median_lat = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
        llm_report = {
            "out_of_scope_refusal_rate": round(refusal_correct / max(len(out_of_scope), 1), 4),
            "in_scope_citation_rate": round(cited_count / max(len(in_scope), 1), 4),
            "median_end_to_end_sec": round(median_lat, 2),
            "avg_end_to_end_sec": round(sum(latencies) / max(len(latencies), 1), 2),
            "logs": qa_logs,
        }
        print(
            f"\nOut-of-scope Refusal Accuracy: {refusal_correct}/{len(out_of_scope)} "
            f"({llm_report['out_of_scope_refusal_rate']*100:.1f}%)"
        )
        print(
            f"In-scope Citation Rate:        {cited_count}/{len(in_scope)} "
            f"({llm_report['in_scope_citation_rate']*100:.1f}%)"
        )
        print(
            f"End-to-End Latency:            median={llm_report['median_end_to_end_sec']:.2f}s, "
            f"avg={llm_report['avg_end_to_end_sec']:.2f}s/query"
        )

    # Save structured results + error analysis draft
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    report = {
        "corpus_chunks": len(chunks),
        "retrieval_summary": summary,
        "retrieval_misses_at_3": misses_by_mode,
        "llm_benchmark": llm_report,
    }
    report_path = results_dir / "eval_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    error_md_path = results_dir / "error_analysis.md"
    lines = ["# Retrieval Error Analysis (Missed at Top-3)\n"]
    for mode in modes:
        lines.append(f"## Mode: `{mode}` ({len(misses_by_mode[mode])} misses)\n")
        if not misses_by_mode[mode]:
            lines.append("- No misses at Top-3.\n")
        for m in misses_by_mode[mode]:
            lines.append(f"- **{m['id']}**: {m['question']}")
            lines.append(f"  - Expected: `{m['expected']}`")
            lines.append(f"  - Top-3 retrieved: `{', '.join(m['top3_got'])}`\n")
    error_md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved full report to '{report_path}' and '{error_md_path}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Vietnamese Traffic Law Hybrid RAG")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval_questions.json"))
    parser.add_argument("--with-llm", action="store_true", help="Also evaluate end-to-end LLM answers")
    args = parser.parse_args()
    run_benchmark(args.data_dir, args.eval_file, with_llm=args.with_llm)


if __name__ == "__main__":
    main()
