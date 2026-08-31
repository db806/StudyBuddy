"""
indexing/bm25_index.py — In-memory BM25Okapi sparse index over chunks
"""
import re
from typing import List, Dict, Any

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None


def _tokenize(text: str) -> List[str]:
    # simple whitespace + lowercase + strip punctuation
    text = text.lower()
    tokens = re.findall(r"\b\w+\b", text)
    return tokens


class BM25Index:
    def __init__(self):
        self.chunk_ids: List[str] = []
        self.chunk_texts: List[str] = []
        self.chunk_metas: List[Dict] = []
        self.tokenized: List[List[str]] = []
        self.bm25 = None

    def build(self, chunks):
        """chunks: List[Chunk]"""
        self.chunk_ids = [c.id for c in chunks]
        self.chunk_texts = [c.text for c in chunks]
        self.chunk_metas = [
            {"source_file": c.source_file, "source_type": c.source_type,
             "page_or_slide": c.page_or_slide, "parent_section": c.parent_section,
             "topic": c.topic}
            for c in chunks
        ]
        self.tokenized = [_tokenize(t) for t in self.chunk_texts]
        if BM25Okapi is None:
            raise ImportError("rank_bm25 not installed. pip install rank_bm25")
        if self.tokenized:
            self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        if self.bm25 is None or not self.chunk_ids:
            return []
        q_tokens = _tokenize(query)
        scores = self.bm25.get_scores(q_tokens)
        # get top-k indices
        import numpy as np
        # argsort descending
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        # Return without strict score filtering if corpus is tiny (IDF negative for single-doc)
        tiny = len(scores) <= 3
        out = []
        for rank, idx in enumerate(top_indices, start=1):
            if not tiny:
                if scores[idx] < 0:
                    continue
                if scores[idx] == 0:
                    if not set(q_tokens) & set(self.tokenized[idx]):
                        continue
            out.append({
                "id": self.chunk_ids[idx],
                "text": self.chunk_texts[idx],
                "metadata": self.chunk_metas[idx],
                "score": float(scores[idx]),
                "rank": rank,
            })
        return out

    def __len__(self):
        return len(self.chunk_ids)


# Singleton for app session — rebuilt on each ingestion
_global_bm25: BM25Index | None = None

def get_bm25() -> BM25Index:
    global _global_bm25
    if _global_bm25 is None:
        _global_bm25 = BM25Index()
    return _global_bm25

def set_bm25(index: BM25Index):
    global _global_bm25
    _global_bm25 = index
