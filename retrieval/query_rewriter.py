"""
retrieval/query_rewriter.py — Resolve ambiguous follow-ups using sliding window memory
Spec 5.4 — Gemini edition
"""
import re
from typing import List, Dict

import config

AMBIGUOUS_PATTERNS = [
    r"^\s*(why|how|what|explain)( though| again| then)?\??\s*$",
    r"\b(it|that|this|they|them|those|these)\b",
    r"^\s*(and|but|so|then)\b",
    r"^\s*(more|elaborate|details?|example)\??\s*$",
    r"^\s*\w{1,3}\??\s*$",
]

def _is_ambiguous(query: str) -> bool:
    q = query.strip().lower()
    if len(q.split()) <= 3:
        return True
    for pat in AMBIGUOUS_PATTERNS:
        if re.search(pat, q, re.IGNORECASE):
            return True
    return False


REWRITE_PROMPT = """You resolve vague follow-up questions using conversation history.

Conversation (most recent last):
{history}

User's new message: "{raw_query}"

Task: If the new message is vague, refers to "it/that/this/why though", or is a short fragment, rewrite it as a standalone explicit question that includes the missing context.
If it is already explicit and complete, return it unchanged.

Return ONLY the rewritten question, no quotes, no explanation.
"""

def rewrite_query(raw_query: str, sliding_turns: List[Dict], client=None) -> str:
    """
    sliding_turns: list of dicts {user_query, resolved_query, answer} — last N turns
    client param kept for compat but ignored; uses Gemini via llm_helper.
    """
    if not _is_ambiguous(raw_query):
        return raw_query

    if not config.GEMINI_API_KEY or not sliding_turns:
        if sliding_turns:
            last = sliding_turns[-1].get("resolved_query") or sliding_turns[-1].get("user_query", "")
            return f"{last} — follow-up: {raw_query}"
        return raw_query

    history_lines = []
    for t in sliding_turns[-3:]:
        history_lines.append(f"User: {t.get('user_query','')}")
        if t.get("answer"):
            ans = t["answer"][:300]
            history_lines.append(f"Assistant: {ans}...")
    history = "\n".join(history_lines) if history_lines else "(no prior conversation)"

    try:
        from llm_helper import gemini_generate
        resolved = gemini_generate(
            REWRITE_PROMPT.format(history=history, raw_query=raw_query),
            temperature=0.1,
            max_tokens=200,
        ).strip().strip('"').strip("'").strip()
        if resolved and 5 < len(resolved) < 500:
            return resolved
    except Exception as e:
        print(f"[query_rewriter] Gemini rewrite failed: {e}")

    return raw_query
