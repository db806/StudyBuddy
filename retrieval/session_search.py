"""
retrieval/session_search.py — Per-session hybrid search (dense cosine + BM25 + RRF)

Uses session-stored chunks/embeddings/bm25 for isolation. No global Chroma.
"""
import math
from typing import List, Dict, Any
import config
from indexing.bm25_index import BM25Index

def _cosine(a: List[float], b: List[float]) -> float:
    # assume normalized embeddings when from sentence-transformers/gemini; but compute anyway
    dot = sum(x*y for x,y in zip(a,b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    if na==0 or nb==0: return 0
    return dot/(na*nb)

def session_dense_search(session: Dict[str,Any], query_emb: List[float], k: int=10) -> List[Dict[str,Any]]:
    chunks = session.get("chunks",[])
    embs = session.get("embeddings",[])
    if not chunks or not embs or len(chunks)!=len(embs):
        return []
    scored=[]
    for idx, (ch, emb) in enumerate(zip(chunks, embs)):
        # cosine similarity (higher is better). Convert to distance-like rank: we sort descending
        sim = _cosine(query_emb, emb)
        scored.append((sim, idx, ch))
    scored.sort(key=lambda x: x[0], reverse=True)
    out=[]
    for rank, (sim, idx, ch) in enumerate(scored[:k], 1):
        out.append({
            "id": ch["id"],
            "text": ch["text"],
            "metadata": {
                "source_file": ch["source_file"],
                "source_type": ch["source_type"],
                "page_or_slide": ch["page_or_slide"],
                "parent_section": ch.get("parent_section",""),
                "topic": ch.get("topic",""),
            },
            "score": float(sim),
            "distance": float(1-sim),
            "rank": rank,
        })
    return out

def session_hybrid_search(session: Dict[str,Any], query_variants: List[str], top_k_dense=None, top_k_sparse=None) -> List[Dict[str,Any]]:
    top_k_dense = top_k_dense or config.TOP_K_DENSE
    top_k_sparse = top_k_sparse or config.TOP_K_SPARSE
    # need query embeddings for each variant
    from indexing.embed import embed_query
    from session_manager import get_session_bm25
    # Build BM25 on fly from session chunks (cached per call)
    # We can get bm25 via helper; build once per search
    sid = session.get("id")
    bm = get_session_bm25(sid) if sid else None

    from retrieval.hybrid_search import reciprocal_rank_fusion
    per_variant=[]
    for variant in query_variants:
        try:
            q_emb = embed_query(variant)
            dense = session_dense_search(session, q_emb, k=top_k_dense)
        except Exception as e:
            print(f"[session_search] dense fail {e}")
            dense=[]
        try:
            sparse = bm.search(variant, k=top_k_sparse) if bm else []
        except Exception as e:
            print(f"[session_search] bm25 fail {e}")
            sparse=[]
        if dense and sparse:
            fused = reciprocal_rank_fusion([dense, sparse], k=config.RRF_K)
        elif dense: fused=dense
        elif sparse: fused=sparse
        else: fused=[]
        per_variant.append(fused)
    if not per_variant: return []
    if len(per_variant)==1: return per_variant[0][:20]
    for lst in per_variant:
        for i, d in enumerate(lst): d["rank"]=i+1
    from retrieval.hybrid_search import reciprocal_rank_fusion as rrf
    final = rrf(per_variant, k=config.RRF_K)
    return final[:20]
