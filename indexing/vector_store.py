"""
indexing/vector_store.py — ChromaDB wrapper
"""
import os
from typing import List, Dict, Any, Tuple
import chromadb
from chromadb.config import Settings
import config

_client = None
_collection = None

def _get_client():
    global _client
    if _client is None:
        os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=config.CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
    return _client

def get_collection():
    global _collection
    if _collection is None:
        client = _get_client()
        _collection = client.get_or_create_collection(
            name=config.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection

def reset_collection():
    """Delete and recreate collection — call on new upload session."""
    global _collection
    client = _get_client()
    try:
        client.delete_collection(config.CHROMA_COLLECTION)
    except Exception:
        pass
    _collection = client.get_or_create_collection(
        name=config.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    return _collection


def add_chunks(chunks, embeddings: List[List[float]]):
    """
    chunks: List[Chunk], embeddings aligned by index
    """
    col = get_collection()
    ids = [c.id for c in chunks]
    docs = [c.text for c in chunks]
    metas = [
        {
            "source_file": c.source_file,
            "source_type": c.source_type,
            "page_or_slide": c.page_or_slide,
            "parent_section": c.parent_section or "",
            "topic": c.topic or "",
        }
        for c in chunks
    ]
    # Chroma requires upsert semantics; add in batches of 100
    BATCH = 100
    for i in range(0, len(ids), BATCH):
        col.add(
            ids=ids[i:i+BATCH],
            documents=docs[i:i+BATCH],
            metadatas=metas[i:i+BATCH],
            embeddings=embeddings[i:i+BATCH],
        )


def search(query_embedding: List[float], k: int = 10) -> List[Dict[str, Any]]:
    """
    Dense search → list of {id, text, metadata, distance}
    """
    col = get_collection()
    res = col.query(query_embeddings=[query_embedding], n_results=k)
    out = []
    if not res["ids"] or not res["ids"][0]:
        return out
    for idx, cid in enumerate(res["ids"][0]):
        out.append({
            "id": cid,
            "text": res["documents"][0][idx],
            "metadata": res["metadatas"][0][idx],
            "distance": res["distances"][0][idx] if res.get("distances") else 0,
            # rank: 1-indexed position
            "rank": idx + 1,
        })
    return out

def count() -> int:
    return get_collection().count()

def get_all_chunks() -> List[Dict[str, Any]]:
    col = get_collection()
    data = col.get()
    out = []
    for i, cid in enumerate(data["ids"]):
        out.append({
            "id": cid,
            "text": data["documents"][i],
            "metadata": data["metadatas"][i],
        })
    return out
