# vn-traffic-law-rag

A hybrid RAG system for answering Vietnamese road traffic law and penalty questions, built from scratch with Python, NumPy, `rank-bm25`, and the Gemini API (no LangChain).

## What it covers
- **Decree 168/2024/ND-CP** (`data/nd168_2024.txt`): administrative fines for cars, motorbikes, bicycles, pedestrians, and driving license point deductions.
- **Law 36/2024/QH15** (`data/luat_36_2024.txt`): road traffic rules, right-of-way, age limits, and license categories (A1, A, B, etc.).

## How it works
1. **Article-aware chunking (`src/chunker.py`)**: Cleans invisible Unicode characters and splits the two laws into **600 chunks** by `Điều` and `Khoản`. When an article is long (e.g., Article 6 for cars or Article 7 for motorbikes), each clause keeps the parent article title at the top so retrieval does not mix up vehicle categories.
2. **Hybrid retrieval (`src/retriever.py`)**: Combines BM25 (exact article numbers, thresholds like `0,25 mg/lít`, and legal terms) with dense cosine similarity in NumPy (`gemini-embedding-001`, cached to `.npy`) using weighted Reciprocal Rank Fusion (`k=60`, `w_bm25=0.35`, `w_dense=1.0`).
3. **Grounded generation (`src/generator.py`)**: Prompts Gemini (`gemini-3.5-flash-lite` with retry/fallback) to answer strictly from retrieved chunks, cite `[Source - Điều X, Khoản Y]`, and refuse out-of-scope questions instead of guessing.

## Setup & Usage

```bash
pip install -r requirements.txt
copy .env.example .env
# Set GEMINI_API_KEY in .env

# Interactive CLI
python app.py

# Run benchmark (BM25 vs Dense vs Hybrid RRF + end-to-end LLM eval)
python evaluate.py --with-llm
```

## Benchmark Results

Evaluated on **25 Vietnamese questions** (`data/eval_questions.json`: 21 in-scope traffic law/penalty questions including colloquial queries + 4 out-of-scope traps).

### Baseline vs. After Fixes

| Mode | Recall@3 (Before -> After) | Recall@5 (Before -> After) | MRR@5 (Before -> After) | NDCG@5 (Before -> After) |
| :--- | :---: | :---: | :---: | :---: |
| BM25 | 76.2% -> **81.0%** | 85.7% -> **90.5%** | 0.609 -> **0.714** | 0.657 -> **0.760** |
| Dense (NumPy) | 95.2% -> **100.0%** | 95.2% -> **100.0%** | 0.873 -> **0.929** | 0.872 -> **0.922** |
| **Hybrid RRF** | 85.7% -> **100.0%** | 95.2% -> **100.0%** | 0.746 -> **0.873** | 0.776 -> **0.885** |

End-to-end (Hybrid RRF + `gemini-3.5-flash-lite`):
- **Out-of-scope refusal accuracy**: **4/4 (100.0%)** (no hallucinated answers on unrelated questions)
- **In-scope answered & cited rate**: **20/21 (95.2%)**, up from 17/21 (81.0%) in baseline
- **Median end-to-end latency**: **2.38s/query** (excluding Free Tier 429 rate-limit waits)

## Error Analysis & What Changed

1. **Zero-width Unicode characters breaking Article parsing**: In the initial run, all three retrievers missed `q09` (bicycle fines, Decree 168 Article 9) and returned Article 8 instead. Inspecting `nd168_2024.txt` showed invisible `\u200b` characters right before `Điều 9.`, causing the regex chunker to merge Article 9 into Article 8. Stripping `[\u200b\u200c\u200d\ufeff]` in `normalize_text()` fixed the split and lifted all three retrievers.
2. **Equal-weight RRF hurting colloquial queries**: Everyday Vietnamese queries (*"vượt đèn đỏ"*, *"uống bia chạy xe máy"*) use different wording from formal legal text (*"không chấp hành hiệu lệnh của đèn tín hiệu giao thông"*). With equal RRF weights (`1.0 / 1.0`), weaker BM25 rankings dragged Hybrid Recall@3 down to 85.7%. Tuning to `w_bm25=0.35, w_dense=1.0` brought Hybrid Recall@3 to 100.0%.
3. **Remaining limitation — cross-referenced clauses (`q11`)**: For *"opening a car door unsafely causing an accident"*, the retriever correctly returned `Decree 168 - Điều 6, Khoản 10`, which states the fine for acts *"specified at point q clause 2 of this Article causing an accident"* without repeating the phrase *"mở cửa xe"*. Because `Khoản 2` was not retrieved alongside `Khoản 10`, the grounded model chose to refuse rather than guess. Supporting multi-hop reference expansion (fetching referenced clauses automatically) is the next logical improvement.
