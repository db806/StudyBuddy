"""
retrieval/hybrid_search.py — Hybrid search + RRF fusion (Spec 5.6)
"""
from typing import List, Dict, Any
from collections import defaultdict

import config
from indexing.embed import embed_query
from indexing.vector_store import search as vector_search
from indexing.bm25_index import get_bm25


def reciprocal_rank_fusion(ranked_lists: List[List[Dict[str, Any]]], k: int = 60) -> List[Dict[str, Any]]:
    """
    RRF: score(d) = sum( 1 / (k + rank) ) over all lists where d appears.
    Each dict must have 'id' and 'rank' (1-indexed).
    Returns deduplicated fused list sorted by fused_score desc, with fused_score field.
    """
    scores: Dict[str, float] = defaultdict(float)
    doc_map: Dict[str, Dict] = {}

    for lst in ranked_lists:
        for doc in lst:
            cid = doc["id"]
            r = doc.get("rank", 999)
            scores[cid] += 1.0 / (k + r)
            if cid not in doc_map:
                doc_map[cid] = doc

    fused = []
    for cid, score in scores.items():
        d = dict(doc_map[cid])  # copy
        d["fused_score"] = score
        fused.append(d)

    fused.sort(key=lambda x: x["fused_score"], reverse=True)
    return fused


def hybrid_search(
    query_variants: List[str],
    top_k_dense: int = None,
    top_k_sparse: int = None,
) -> List[Dict[str, Any]]:
    """
    For each query variant: dense + sparse → RRF fusion.
    Then RRF again across variants → candidate pool ~15-20 unique chunks.
    Each returned doc has {id, text, metadata, fused_score, ...}
    """
    top_k_dense = top_k_dense or config.TOP_K_DENSE
    top_k_sparse = top_k_sparse or config.TOP_K_SPARSE

    bm25 = get_bm25()
    per_variant_fused: List[List[Dict[str, Any]]] = []

    for variant in query_variants:
        # Dense
        try:
            q_emb = embed_query(variant)
            dense_hits = vector_search(q_emb, k=top_k_dense)
        except Exception as e:
            print(f"[hybrid_search] dense search error: {e}")
            dense_hits = []

        # Sparse
        try:
            sparse_hits = bm25.search(variant, k=top_k_sparse)
        except Exception as e:
            print(f"[hybrid_search] sparse search error: {e}")
            sparse_hits = []

        # RRF per variant (if both non-empty)
        if dense_hits and sparse_hits:
            fused = reciprocal_rank_fusion([dense_hits, sparse_hits], k=config.RRF_K)
        elif dense_hits:
            fused = dense_hits
        elif sparse_hits:
            fused = sparse_hits
        else:
            fused = []

        per_variant_fused.append(fused)

    if not per_variant_fused:
        return []

    if len(per_variant_fused) == 1:
        # dedup already; return top ~20
        return per_variant_fused[0][:20]

    # RRF across variants (need rank field)
    # Assign rank within each fused list for cross-variant RRF
    for lst in per_variant_fused:
        for i, doc in enumerate(lst):
            doc["rank"] = i + 1

    final = reciprocal_rank_fusion(per_variant_fused, k=config.RRF_K)
    return final[:20]
