"""SQLite-persisted Hybrid Vector Knowledge Base (OpenAI embeddings with NumPy TF-IDF fallback)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from src.config import get_settings
from src.data.database import fetch_knowledge_chunks, replace_knowledge_chunks
from src.data.models import KnowledgeChunk

KNOWLEDGE_DOCS_DIR = Path(__file__).resolve().parent / "knowledge_docs"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in",
    "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "will", "with",
}


def _tokenize_ngrams(text: str) -> list[str]:
    tokens = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


def _compute_tfidf_matrix(docs: list[str]) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """Build vocabulary, IDF vector, and L2-normalized TF-IDF document matrix."""
    tokenized = [_tokenize_ngrams(d) for d in docs]
    df: Counter[str] = Counter()
    for toks in tokenized:
        df.update(set(toks))

    vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
    n_docs = len(docs)
    n_terms = len(vocab)
    if n_docs == 0 or n_terms == 0:
        return {}, np.zeros((0,), dtype=np.float32), np.zeros((0, 0), dtype=np.float32)

    idf = np.zeros(n_terms, dtype=np.float32)
    for term, idx in vocab.items():
        idf[idx] = math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0

    mat = np.zeros((n_docs, n_terms), dtype=np.float32)
    for row_idx, toks in enumerate(tokenized):
        counts = Counter(toks)
        total = max(1, len(toks))
        for term, cnt in counts.items():
            col_idx = vocab.get(term)
            if col_idx is not None:
                mat[row_idx, col_idx] = (cnt / total) * idf[col_idx]
        norm = float(np.linalg.norm(mat[row_idx]))
        if norm > 0.0:
            mat[row_idx] /= norm

    return vocab, idf, mat


def _tfidf_query_scores(
    query: str, vocab: dict[str, int], idf: np.ndarray, doc_mat: np.ndarray
) -> np.ndarray:
    if not vocab or doc_mat.size == 0:
        return np.zeros((doc_mat.shape[0] if doc_mat.ndim == 2 else 0,), dtype=np.float32)
    toks = _tokenize_ngrams(query)
    counts = Counter(toks)
    total = max(1, len(toks))
    q_vec = np.zeros(len(vocab), dtype=np.float32)
    for term, cnt in counts.items():
        idx = vocab.get(term)
        if idx is not None:
            q_vec[idx] = (cnt / total) * idf[idx]
    norm = float(np.linalg.norm(q_vec))
    if norm > 0.0:
        q_vec /= norm
    return doc_mat @ q_vec


def _parse_markdown_sections(doc_path: Path) -> list[dict]:
    """Split a markdown document by '##' section headings into structured chunks."""
    text = doc_path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^##\s+", text)
    chunks: list[dict] = []

    for idx, section in enumerate(sections):
        section = section.strip()
        if not section or section.startswith("# "):
            if "\n## " in section or (idx == 0 and section.startswith("# ")):
                continue

        lines = section.splitlines()
        title = lines[0].strip()
        body_lines = lines[1:]

        category = "product"
        product = "All"
        cleaned_lines: list[str] = []

        for line in body_lines:
            if line.lower().startswith("category:"):
                category = line.split(":", 1)[1].strip().lower()
            elif line.lower().startswith("product:"):
                product = line.split(":", 1)[1].strip()
            else:
                cleaned_lines.append(line)

        content = "\n".join(cleaned_lines).strip()
        if not content:
            continue

        chunks.append(
            {
                "chunk_id": f"{doc_path.stem}__{idx:02d}",
                "doc_name": doc_path.name,
                "category": category,
                "title": title,
                "content": f"{title}\n{content}",
                "metadata": {"product": product, "doc_name": doc_path.name},
            }
        )
    return chunks


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class SQLiteHybridVectorStore:
    """Persists banking policy/product chunks & embeddings in SQLite."""

    def __init__(self, database_url: str | None = None, docs_dir: Path | None = None) -> None:
        self.database_url = database_url
        self.docs_dir = docs_dir or KNOWLEDGE_DOCS_DIR

    def _compute_openai_embeddings(self, texts: list[str]) -> list[list[float]] | None:
        settings = get_settings()
        if not settings.has_valid_openai_key:
            return None
        try:
            from langchain_openai import OpenAIEmbeddings

            embedder = OpenAIEmbeddings(
                model=settings.openai_embedding_model,
                api_key=settings.openai_api_key,
            )
            return embedder.embed_documents(texts)
        except Exception:
            return None

    def index_documents(self, force: bool = False) -> int:
        """Load markdown docs, compute embeddings (OpenAI or NumPy TF-IDF), and persist in SQLite."""
        parsed: list[dict] = []
        for md_file in sorted(self.docs_dir.glob("*.md")):
            parsed.extend(_parse_markdown_sections(md_file))

        if not parsed:
            return 0

        settings = get_settings()
        desired_provider = "openai" if settings.has_valid_openai_key else "tfidf"
        existing = fetch_knowledge_chunks(self.database_url)

        if (
            existing
            and not force
            and len(existing) == len(parsed)
            and not (desired_provider == "openai" and existing[0].embedding_provider != "openai")
        ):
            return len(existing)

        texts = [c["content"] for c in parsed]
        openai_vectors = self._compute_openai_embeddings(texts) if desired_provider == "openai" else None
        provider_used = "openai" if openai_vectors is not None else "tfidf"
        _, _, tfidf_mat = _compute_tfidf_matrix(texts)

        new_rows: list[KnowledgeChunk] = []
        for idx, item in enumerate(parsed):
            vec = openai_vectors[idx] if openai_vectors is not None else tfidf_mat[idx].tolist()
            new_rows.append(
                KnowledgeChunk(
                    chunk_id=item["chunk_id"],
                    doc_name=item["doc_name"],
                    category=item["category"],
                    title=item["title"],
                    content=item["content"],
                    metadata_json=json.dumps(item["metadata"]),
                    embedding_json=json.dumps(vec),
                    embedding_provider=provider_used,
                )
            )

        replace_knowledge_chunks(new_rows, self.database_url)
        return len(new_rows)

    def search(self, query: str, category: str | None = None, top_k: int = 4) -> list[dict]:
        """Search product/offer/compliance chunks using dense/TF-IDF + lexical overlap hybrid scoring."""
        rows = fetch_knowledge_chunks(self.database_url)
        if not rows:
            self.index_documents()
            rows = fetch_knowledge_chunks(self.database_url)
        if not rows:
            return []

        filtered_rows = (
            [r for r in rows if r.category.lower() == category.lower()]
            if category and category.lower() != "all"
            else rows
        )
        if not filtered_rows:
            filtered_rows = rows

        corpus = [f"{r.title} {r.content}" for r in filtered_rows]
        vocab, idf, doc_mat = _compute_tfidf_matrix(corpus)
        tfidf_scores = _tfidf_query_scores(query, vocab, idf, doc_mat)
        query_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))

        openai_q_vec: list[float] | None = None
        if filtered_rows[0].embedding_provider == "openai":
            emb_res = self._compute_openai_embeddings([query])
            if emb_res:
                openai_q_vec = emb_res[0]

        scored: list[tuple[float, KnowledgeChunk]] = []
        for idx, row in enumerate(filtered_rows):
            lexical = float(tfidf_scores[idx]) if idx < len(tfidf_scores) else 0.0
            title_tokens = set(re.findall(r"[a-z0-9]+", row.title.lower()))
            overlap = len(query_tokens & title_tokens) / max(1, len(query_tokens))

            if openai_q_vec is not None:
                stored_vec = json.loads(row.embedding_json)
                dense = _cosine_similarity(openai_q_vec, stored_vec)
                score = 0.65 * dense + 0.25 * lexical + 0.10 * overlap
            else:
                score = 0.80 * lexical + 0.20 * overlap

            scored.append((score, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "chunk_id": row.chunk_id,
                "category": row.category,
                "title": row.title,
                "doc_name": row.doc_name,
                "content": row.content,
                "metadata": json.loads(row.metadata_json),
                "relevance_score": round(float(score), 4),
                "embedding_provider": row.embedding_provider,
            }
            for score, row in scored[:top_k]
        ]
