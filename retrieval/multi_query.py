"""
retrieval/multi_query.py — Expand query into paraphrases (Spec 5.5) Gemini edition
"""
from typing import List
import config

MULTI_QUERY_PROMPT = """Generate {n} alternate phrasings of the following question. Same intent, different wording.
Question: "{query}"

Return ONLY a JSON array of strings, e.g. ["...", "...", "..."] — no markdown, no extra keys.
"""

def multi_query(resolved_query: str, client=None, n: int = 3) -> List[str]:
    """
    Returns [resolved_query] + n paraphrases (total n+1 variants)
    client param kept for compat but ignored; uses Gemini.
    """
    if not config.GEMINI_API_KEY:
        return [resolved_query]

    try:
        import json, re
        from llm_helper import gemini_generate, extract_json
        raw = gemini_generate(
            MULTI_QUERY_PROMPT.format(query=resolved_query, n=n),
            temperature=0.7,
            max_tokens=500,
        )
        raw = extract_json(raw)
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            paraphrases = [p.strip() for p in parsed if isinstance(p, str) and p.strip()][:n]
            return [resolved_query] + paraphrases
    except Exception as e:
        print(f"[multi_query] failed: {e}")

    return [resolved_query]
