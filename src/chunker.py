"""Article-aware chunker for Vietnamese legal documents (Decree 168/2024 & Law 36/2024).

Preserves the legal hierarchy (Document -> Chapter -> Article -> Clause) so that
splitting a long Article into Clauses never loses the Article header context
(e.g., whether the penalties apply to cars in Article 6 or motorbikes in Article 7).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional


CHAPTER_RE = re.compile(r"^(Chương\s+[IVXLCDM\d]+[^\n]*)$", re.IGNORECASE | re.MULTILINE)
ARTICLE_RE = re.compile(r"^(Điều\s+(\d+)\.\s*[^\n]*)", re.MULTILINE)
CLAUSE_RE = re.compile(r"(?m)^(\d+)\.\s+")


@dataclass
class LegalChunk:
    chunk_id: str
    source_id: str
    source_name: str
    chapter: str
    article_num: str
    article_title: str
    clause_num: Optional[str]
    text: str

    def citation(self) -> str:
        if self.clause_num:
            return f"{self.source_name} - Điều {self.article_num}, Khoản {self.clause_num}"
        return f"{self.source_name} - Điều {self.article_num}"


def read_document_text(path: Path) -> str:
    """Read UTF-8 .txt or .docx legal document."""
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8-sig")
    if suffix == ".docx":
        try:
            import docx  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "python-docx is required to read .docx files. Run: pip install python-docx"
            ) from exc
        document = docx.Document(str(path))
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)
    raise ValueError(f"Unsupported file format: {path.suffix}. Use .txt or .docx.")


def normalize_text(raw: str) -> str:
    """Clean invisible Unicode characters, line endings, and redundant whitespace."""
    # Strip zero-width spaces / BOM that can break Article heading regexes
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned


def _split_long_text_with_overlap(text: str, max_chars: int, overlap: int) -> List[str]:
    if len(text) <= max_chars:
        return [text]
    parts: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            # Prefer breaking on a newline or sentence boundary
            newline_pos = text.rfind("\n", start + max_chars // 2, end)
            period_pos = text.rfind(". ", start + max_chars // 2, end)
            cut = max(newline_pos, period_pos)
            if cut > start:
                end = cut + 1
        parts.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return parts


def chunk_legal_document(
    text: str,
    source_id: str,
    source_name: str,
    max_article_chars: int = 1800,
    max_clause_chars: int = 2200,
    overlap_chars: int = 200,
) -> List[LegalChunk]:
    """Split a Vietnamese legal document by Article, and by Clause when an Article is long."""
    cleaned = normalize_text(text)
    article_matches = list(ARTICLE_RE.finditer(cleaned))
    if not article_matches:
        raise ValueError(
            f"No 'Điều <num>.' headings found in {source_name}. "
            "Check that the file contains clean Vietnamese legal text."
        )

    chapter_matches = list(CHAPTER_RE.finditer(cleaned))
    chunks: List[LegalChunk] = []

    def current_chapter_at(pos: int) -> str:
        chap = ""
        for cm in chapter_matches:
            if cm.start() <= pos:
                chap = cm.group(1).strip()
            else:
                break
        return chap

    for idx, match in enumerate(article_matches):
        start = match.start()
        end = article_matches[idx + 1].start() if idx + 1 < len(article_matches) else len(cleaned)
        article_block = cleaned[start:end].strip()
        article_num = match.group(2).strip()
        article_title = match.group(1).strip()
        chapter = current_chapter_at(start)

        # Keep concise articles intact as a single chunk
        if len(article_block) <= max_article_chars:
            header = f"[{source_name} | {chapter}]\n" if chapter else f"[{source_name}]\n"
            chunks.append(
                LegalChunk(
                    chunk_id=f"{source_id}_d{article_num}",
                    source_id=source_id,
                    source_name=source_name,
                    chapter=chapter,
                    article_num=article_num,
                    article_title=article_title,
                    clause_num=None,
                    text=header + article_block,
                )
            )
            continue

        # Split long articles by Clause while prepending the Article title to every clause
        body_start = match.end() - start
        body = article_block[body_start:].strip()
        clause_matches = list(CLAUSE_RE.finditer(body))

        if not clause_matches:
            for part_idx, part in enumerate(
                _split_long_text_with_overlap(article_block, max_clause_chars, overlap_chars),
                start=1,
            ):
                prefix = f"[{source_name} | {article_title}]\n"
                chunks.append(
                    LegalChunk(
                        chunk_id=f"{source_id}_d{article_num}_p{part_idx}",
                        source_id=source_id,
                        source_name=source_name,
                        chapter=chapter,
                        article_num=article_num,
                        article_title=article_title,
                        clause_num=None,
                        text=prefix + part,
                    )
                )
            continue

        for c_idx, cm in enumerate(clause_matches):
            c_start = cm.start()
            c_end = clause_matches[c_idx + 1].start() if c_idx + 1 < len(clause_matches) else len(body)
            clause_num = cm.group(1).strip()
            clause_text = body[c_start:c_end].strip()
            header = f"[{source_name} | {article_title}]\n"

            if len(clause_text) <= max_clause_chars:
                chunks.append(
                    LegalChunk(
                        chunk_id=f"{source_id}_d{article_num}_k{clause_num}",
                        source_id=source_id,
                        source_name=source_name,
                        chapter=chapter,
                        article_num=article_num,
                        article_title=article_title,
                        clause_num=clause_num,
                        text=header + clause_text,
                    )
                )
            else:
                for p_idx, part in enumerate(
                    _split_long_text_with_overlap(clause_text, max_clause_chars, overlap_chars),
                    start=1,
                ):
                    chunks.append(
                        LegalChunk(
                            chunk_id=f"{source_id}_d{article_num}_k{clause_num}_p{p_idx}",
                            source_id=source_id,
                            source_name=source_name,
                            chapter=chapter,
                            article_num=article_num,
                            article_title=article_title,
                            clause_num=clause_num,
                            text=header + part,
                        )
                    )

    return chunks


def load_corpus_chunks(data_dir: Path) -> List[LegalChunk]:
    """Load and chunk Decree 168/2024 and Law 36/2024 from data_dir."""
    sources = [
        ("nd168_2024", "NĐ 168/2024/NĐ-CP", ["nd168_2024.txt", "nd168_2024.docx"]),
        ("luat_36_2024", "Luật 36/2024/QH15", ["luat_36_2024.txt", "luat_36_2024.docx"]),
    ]
    all_chunks: List[LegalChunk] = []
    loaded_any = False

    for source_id, source_name, candidates in sources:
        file_path = next((data_dir / name for name in candidates if (data_dir / name).exists()), None)
        if file_path is None:
            continue
        loaded_any = True
        raw_text = read_document_text(file_path)
        doc_chunks = chunk_legal_document(raw_text, source_id=source_id, source_name=source_name)
        all_chunks.extend(doc_chunks)

    if not loaded_any:
        raise FileNotFoundError(
            f"No legal source files found in '{data_dir}'. "
            "Place 'nd168_2024.txt' (or .docx) and/or 'luat_36_2024.txt' (or .docx) in data/."
        )

    return all_chunks


def save_chunks_json(chunks: List[LegalChunk], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in chunks], f, ensure_ascii=False, indent=2)
