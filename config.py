"""
config.py — Central configuration for Smart Study Buddy (Gemini edition)
Loads API keys from environment / .env and defines constants.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────
# REQUIRED: Free Gemini key from https://aistudio.google.com/app/apikey
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "") or os.getenv("GOOGLE_GENAI_API_KEY", "")
# Backward compat: also accept old var names if user still has them (unused)
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
# Optional embedding provider keys (voyage/openai) — only if you switch provider
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ── Model choices ─────────────────────────────────────────────────────
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")  # free tier default; also gemini-1.5-flash works
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "models/text-embedding-004")
# Legacy var for compat
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", GEMINI_MODEL)

# Embedding provider: auto | gemini | local | voyage | openai
# auto → gemini if GEMINI_API_KEY set else local (free, no key)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "auto")
LOCAL_EMBED_MODEL = os.getenv("LOCAL_EMBED_MODEL", "all-MiniLM-L6-v2")

# ── Retrieval tuning ──────────────────────────────────────────────────
TOP_K_DENSE = 10
TOP_K_SPARSE = 10
TOP_K_RERANK = 5
RRF_K = 60
CONFIDENCE_THRESHOLD = 0.40

# ── Memory ───────────────────────────────────────────────────────────
SLIDING_WINDOW_SIZE = 8
STRUGGLE_THRESHOLD_SIMPLIFY = 2
STRUGGLE_THRESHOLD_WORKED = 3

# ── Chunking ─────────────────────────────────────────────────────────
MAX_CHARS_PER_STRUCTURAL_SECTION = 6000
ENABLE_SEMANTIC_CHUNKING = True

# ── Chroma ───────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
CHROMA_COLLECTION = "study_buddy_chunks"

# ── Self-RAG ─────────────────────────────────────────────────────────
SELF_RAG_ENABLED = os.getenv("SELF_RAG_ENABLED", "true").lower() in ("1","true","yes")
SELF_RAG_MAX_ITERS = int(os.getenv("SELF_RAG_MAX_ITERS", "2"))  # 1 initial + 1 refine retry
SELF_RAG_RELEVANCE_THRESHOLD = float(os.getenv("SELF_RAG_RELEVANCE_THRESHOLD", "6.0"))  # 0-10 scale
SELF_RAG_GROUNDING_THRESHOLD = float(os.getenv("SELF_RAG_GROUNDING_THRESHOLD", "7.0"))
SELF_RAG_ANSWER_THRESHOLD = float(os.getenv("SELF_RAG_ANSWER_THRESHOLD", "7.0"))
SELF_RAG_DECIDE_ENABLED = os.getenv("SELF_RAG_DECIDE_ENABLED", "true").lower() in ("1","true","yes")  # Step 1: decide retrieve or not

# ── Notes ────────────────────────────────────────────────────────────
NOTES_MODEL = GEMINI_MODEL

# ── Helpers ──────────────────────────────────────────────────────────
def validate_keys():
    missing = []
    if not GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY (get free at https://aistudio.google.com/app/apikey)")
    if EMBEDDING_PROVIDER == "voyage" and not VOYAGE_API_KEY:
        missing.append("VOYAGE_API_KEY (required when EMBEDDING_PROVIDER=voyage)")
    if EMBEDDING_PROVIDER == "openai" and not OPENAI_API_KEY:
        missing.append("OPENAI_API_KEY (required when EMBEDDING_PROVIDER=openai)")
    if EMBEDDING_PROVIDER == "gemini" and not GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY (required when EMBEDDING_PROVIDER=gemini)")
    return missing

def get_gemini_key():
    return GEMINI_API_KEY
