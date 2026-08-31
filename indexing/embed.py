"""
indexing/embed.py — Embedding abstraction (Gemini free / Voyage / OpenAI / local sentence-transformers)
"""
from typing import List
import config

_local_model = None

def _get_local_model():
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer
        _local_model = SentenceTransformer(config.LOCAL_EMBED_MODEL)
    return _local_model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Dispatches based on config.EMBEDDING_PROVIDER:
      auto   → gemini if GEMINI_API_KEY set else local
      gemini → Gemini text-embedding-004 (free)
      voyage → Voyage AI voyage-3
      openai → OpenAI text-embedding-3-small
      local  → sentence-transformers
    """
    provider = config.EMBEDDING_PROVIDER
    if provider == "auto":
        if config.GEMINI_API_KEY:
            provider = "gemini"
        elif config.VOYAGE_API_KEY:
            provider = "voyage"
        elif config.OPENAI_API_KEY:
            provider = "openai"
        else:
            provider = "local"

    if provider == "gemini":
        return _embed_gemini(texts, task_type="retrieval_document")
    elif provider == "voyage":
        return _embed_voyage(texts)
    elif provider == "openai":
        return _embed_openai(texts)
    else:
        return _embed_local(texts)


def embed_query(query: str) -> List[float]:
    # For gemini, use retrieval_query task type for better recall
    provider = config.EMBEDDING_PROVIDER
    if provider == "gemini" or (provider == "auto" and config.GEMINI_API_KEY):
        return _embed_gemini([query], task_type="retrieval_query")[0]
    return embed_texts([query])[0]


def _embed_local(texts: List[str]) -> List[List[float]]:
    model = _get_local_model()
    embs = model.encode(texts, normalize_embeddings=True)
    return [e.tolist() if hasattr(e, "tolist") else list(e) for e in embs]

def _embed_gemini(texts: List[str], task_type="retrieval_document") -> List[List[float]]:
    from llm_helper import gemini_embed
    return gemini_embed(texts, task_type=task_type)


def _embed_voyage(texts: List[str]) -> List[List[float]]:
    try:
        import voyageai
        vo = voyageai.Client(api_key=config.VOYAGE_API_KEY)
        result = vo.embed(texts, model="voyage-3", input_type="document")
        return result.embeddings
    except ImportError:
        import requests
        resp = requests.post(
            "https://api.voyageai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {config.VOYAGE_API_KEY}", "Content-Type": "application/json"},
            json={"input": texts, "model": "voyage-3"},
            timeout=30,
        )
        resp.raise_for_status()
        return [d["embedding"] for d in resp.json()["data"]]


def _embed_openai(texts: List[str]) -> List[List[float]]:
    from openai import OpenAI
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [d.embedding for d in resp.data]
