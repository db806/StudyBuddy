"""
retrieval/reranker.py — LLM-score reranking + confidence (Spec 5.7) Gemini edition
Default strategy (b): one Gemini call scores each chunk 0-10.
Falls back to local cross-encoder if GEMINI key missing.
"""
import re
import json
from typing import List, Dict, Any, Tuple
import config

RERANK_PROMPT = """You are a relevance scorer. Score each passage 0-10 for how well it answers the question.

Question: "{query}"

Passages:
{passages}

Return ONLY valid JSON array like [{{"id": "chunk_id", "score": 7}}, ...] — no markdown, ordered same as input.
Score 10 = directly answers, 0 = irrelevant.
"""

# ── Gemini rerank ───────────────────────────────────────────────────
def _llm_rerank(query: str, candidates: List[Dict[str, Any]], client, top_k: int) -> Tuple[List[Dict], float]:
    passages_text = ""
    for c in candidates:
        meta = c.get("metadata", {})
        cite = f"{meta.get('source_file','')} p.{meta.get('page_or_slide','')}"
        passages_text += f'\n--- CHUNK {c["id"]} ({cite}) ---\n{c["text"][:800]}\n'

    try:
        from llm_helper import gemini_generate, extract_json
        raw = gemini_generate(
            RERANK_PROMPT.format(query=query, passages=passages_text),
            temperature=0,
            max_tokens=2000,
        )
        raw = extract_json(raw)
        parsed = json.loads(raw)
        score_map = {item["id"]: float(item["score"]) for item in parsed if "id" in item and "score" in item}
    except Exception as e:
        print(f"[reranker] Gemini rerank failed: {e}")
        sorted_cands = sorted(candidates, key=lambda x: x.get("fused_score", 0), reverse=True)
        top = sorted_cands[:top_k]
        avg = sum(c.get("fused_score", 0) for c in top) / max(len(top), 1)
        confidence = min(1.0, avg * 15)
        for c in top:
            c["rerank_score"] = c.get("fused_score", 0)
        return top, confidence

    for c in candidates:
        c["rerank_score"] = score_map.get(c["id"], 0)

    candidates_sorted = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    top = candidates_sorted[:top_k]
    avg_score = sum(c["rerank_score"] for c in top) / max(len(top), 1)
    confidence = avg_score / 10.0

    return top, confidence


# ── Cross-encoder rerank (optional local) ────────────────────────────
_cross_encoder = None

def _get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder
        _cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _cross_encoder

def _cross_encoder_rerank(query: str, candidates: List[Dict[str, Any]], top_k: int) -> Tuple[List[Dict], float]:
    try:
        ce = _get_cross_encoder()
        pairs = [(query, c["text"]) for c in candidates]
        scores = ce.predict(pairs)
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)
        candidates_sorted = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        top = candidates_sorted[:top_k]
        import math
        avg = sum(c["rerank_score"] for c in top) / max(len(top), 1)
        confidence = 1 / (1 + math.exp(-avg))
        return top, confidence
    except Exception as e:
        print(f"[reranker] cross-encoder failed: {e}")
        sorted_cands = sorted(candidates, key=lambda x: x.get("fused_score", 0), reverse=True)
        return sorted_cands[:top_k], 0.5


# ── Public API ───────────────────────────────────────────────────────
def rerank(query: str, candidates: List[Dict[str, Any]], client=None, top_k: int = None) -> Tuple[List[Dict[str, Any]], float]:
    """
    Rerank candidates → top_k with scores.
    client param kept for compat; uses Gemini if key set.
    """
    if not candidates:
        return [], 0.0

    top_k = top_k or config.TOP_K_RERANK

    if config.GEMINI_API_KEY:
        return _llm_rerank(query, candidates, client, top_k)

    try:
        return _cross_encoder_rerank(query, candidates, top_k)
    except Exception:
        sorted_cands = sorted(candidates, key=lambda x: x.get("fused_score", 0), reverse=True)
        return sorted_cands[:top_k], 0.5
