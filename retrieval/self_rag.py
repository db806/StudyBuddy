"""
retrieval/self_rag.py — Self-Reflective RAG (Self-RAG) loop

Implements the 6-step flow from the diagram (using Gemini free tier):
 1. Decide: Retrieve or Not?   → LLM judges if external knowledge is needed
 2. Retrieval                 → hybrid_search + rerank (caller does this)
 3. Generate                  → answer_agent (caller does this)
 4. Self-Reflect (Judge)      → LLM critically evaluates retrieval/context/answer
 5. Refine (If Needed)        → rewrite query / expand context and retry
 6. Final Answer              → grounded, accurate response

Four judge questions (diagram bottom section):
 1. Should retrieval happen?
 2. Are retrieved documents relevant?
 3. Is response grounded in retrieved documents?
 4. Does response actually answer the user's question?

Falls back gracefully when GEMINI_API_KEY is missing (skips LLM judges, uses heuristics).
"""

import json
import re
from typing import List, Dict, Any, Tuple
import config

# ── Prompts ──────────────────────────────────────────────────────────

DECIDE_PROMPT = """You are a retrieval decision gate for a study assistant that answers from the student's uploaded notes (PDF/PPTX/images).

Question: "{query}"

Task: Decide if this question NEEDS retrieval from the student's notes to answer correctly.
- Retrieve = YES if the question asks about a concept, definition, fact, formula, slide, page, or anything that could be in the study material.
- Retrieve = NO only if it is pure chitchat (hello, thanks, how are you), a meta question about the assistant itself, or answerable with no factual knowledge (e.g. "what is 2+2?" without context — still say YES if the notes might contain it, be conservative).

Return ONLY JSON: {{"should_retrieve": true/false, "reason": "1-line reason", "confidence": 0.0-1.0}}
No markdown.
"""

JUDGE_PROMPT = """You are a Self-RAG judge. Critically evaluate the retrieval and answer.

User Question: "{query}"

Retrieved Context (top chunks):
{context}

Generated Answer:
{answer}

Evaluate FOUR dimensions (0-10 each, 10=perfect):

1. relevance: Are the retrieved documents relevant to the question? Do they relate and are they useful for answering?
2. grounded: Is the answer fully supported by the provided context? Are any statements made that are NOT backed by the context? Flag hallucinations.
3. completeness: Does the response directly address what the user asked? Is it complete and helpful? Does it miss parts of the question?
4. citation_quality: Does the answer cite sources inline correctly [Source: file — p.X] for factual claims?

Also give:
- overall_satisfied: true/false — true only if relevance>=6 AND grounded>=7 AND completeness>=7 AND no hallucination
- issues: list of specific problems found (e.g. "chunk 2 is irrelevant", "sentence 'X causes Y' not in context")
- feedback: 1-2 line instruction on how to fix if not satisfied (e.g. "retrieve with synonyms for 'photosynthesis'", "remove unsupported claim about X")

Return ONLY valid JSON:
{{
  "relevance": 7,
  "grounded": 8,
  "completeness": 9,
  "citation_quality": 8,
  "overall_satisfied": true,
  "issues": [],
  "feedback": ""
}}
No markdown, no extra keys.
"""

REFINE_QUERY_PROMPT = """The previous retrieval/answer had issues:

Question: "{query}"
Issues: {issues}
Feedback: {feedback}

Previous retrieved context was not fully relevant/grounded. Generate 2 better search queries that would retrieve the missing evidence.
These should be paraphrases / keyword expansions that target the missing information.

Return ONLY JSON array: ["query 1", "query 2"]
"""


# ── Step 1: Decide Retrieve or Not? ─────────────────────────────────

def should_retrieve(query: str) -> Dict[str, Any]:
    """
    Returns {should_retrieve: bool, reason: str, confidence: float, is_chitchat: bool}
    Heuristic fallback when no LLM.
    """
    q = query.strip()
    if not q:
        return {"should_retrieve": False, "reason": "Empty query", "confidence": 1.0, "is_chitchat": True}

    # Fast heuristics for obvious chitchat (no LLM needed)
    chitchat_patterns = [
        r"^(hi|hello|hey|thanks|thank you|bye|good morning|good night|how are you)[.!?]*$",
        r"^(who are you|what can you do|help)$",
    ]
    lower = q.lower().strip(" .!?")
    for pat in chitchat_patterns:
        if re.match(pat, lower, re.IGNORECASE):
            return {"should_retrieve": False, "reason": "Chitchat / greeting", "confidence": 0.95, "is_chitchat": True}

    # If Self-RAG decide disabled, always retrieve
    if not config.SELF_RAG_DECIDE_ENABLED:
        return {"should_retrieve": True, "reason": "Decide step disabled — default retrieve", "confidence": 1.0, "is_chitchat": False}

    # No LLM key → default retrieve for study material
    if not config.GEMINI_API_KEY:
        return {"should_retrieve": True, "reason": "No LLM — default retrieve (study buddy must ground)", "confidence": 0.7, "is_chitchat": False}

    try:
        from llm_helper import gemini_generate, extract_json
        raw = gemini_generate(
            DECIDE_PROMPT.format(query=q),
            temperature=0,
            max_tokens=300,
        )
        raw = extract_json(raw)
        parsed = json.loads(raw)
        should = bool(parsed.get("should_retrieve", True))
        return {
            "should_retrieve": should,
            "reason": parsed.get("reason", ""),
            "confidence": float(parsed.get("confidence", 0.7)),
            "is_chitchat": not should,
        }
    except Exception as e:
        print(f"[self_rag] decide failed: {e} — default retrieve")
        return {"should_retrieve": True, "reason": f"Decide failed, default retrieve ({e})", "confidence": 0.5, "is_chitchat": False}


# ── Step 4: Self-Reflect (Judge) ────────────────────────────────────

def _build_judge_context(chunks: List[Dict[str, Any]]) -> str:
    blocks = []
    for c in chunks:
        meta = c.get("metadata", {})
        src = meta.get("source_file", "?")
        page = meta.get("page_or_slide", "?")
        stype = meta.get("source_type", "pdf")
        loc = f"p.{page}" if stype == "pdf" else f"slide {page}" if stype == "pptx" else "image"
        blocks.append(f"--- CHUNK {c['id']} | {src} — {loc} | topic: {meta.get('topic','')} ---\n{c['text'][:900]}\n")
    return "\n".join(blocks) if blocks else "(no context retrieved)"


def self_judge(query: str, chunks: List[Dict[str, Any]], answer: str) -> Dict[str, Any]:
    """
    Judge relevance, groundedness, completeness, citation quality.
    Returns dict with scores + overall_satisfied + issues + feedback
    """
    # No LLM → heuristic judge
    if not config.GEMINI_API_KEY:
        return _heuristic_judge(query, chunks, answer)

    context = _build_judge_context(chunks)
    prompt = JUDGE_PROMPT.format(query=query, context=context, answer=answer[:3500])

    try:
        from llm_helper import gemini_generate, extract_json
        raw = gemini_generate(
            prompt,
            temperature=0,
            max_tokens=800,
        )
        raw = extract_json(raw)
        parsed = json.loads(raw)
        # normalize
        relevance = float(parsed.get("relevance", 5))
        grounded = float(parsed.get("grounded", 5))
        completeness = float(parsed.get("completeness", 5))
        citation_quality = float(parsed.get("citation_quality", 5))
        overall = bool(parsed.get("overall_satisfied", False))
        # Enforce threshold logic even if LLM says satisfied but scores low
        if not overall:
            pass  # respect LLM
        else:
            if relevance < config.SELF_RAG_RELEVANCE_THRESHOLD or grounded < config.SELF_RAG_GROUNDING_THRESHOLD or completeness < config.SELF_RAG_ANSWER_THRESHOLD:
                overall = False
                # append reason
                issues = parsed.get("issues", [])
                issues.append(f"Scores below threshold (rel {relevance}, grd {grounded}, comp {completeness})")
                parsed["issues"] = issues

        return {
            "relevance": relevance,
            "grounded": grounded,
            "completeness": completeness,
            "citation_quality": citation_quality,
            "overall_satisfied": overall,
            "issues": parsed.get("issues", []),
            "feedback": parsed.get("feedback", ""),
        }
    except Exception as e:
        print(f"[self_rag] judge failed: {e} — falling back to heuristic")
        return _heuristic_judge(query, chunks, answer)


def _heuristic_judge(query: str, chunks: List[Dict[str, Any]], answer: str) -> Dict[str, Any]:
    """Fallback when no LLM: simple overlap heuristics."""
    q_tokens = set(re.findall(r"\w+", query.lower()))
    relevance_scores = []
    for c in chunks:
        c_tokens = set(re.findall(r"\w+", c["text"].lower()))
        overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
        relevance_scores.append(overlap)
    avg_rel = sum(relevance_scores) / max(len(relevance_scores), 1)
    relevance = avg_rel * 10  # scale 0-10

    # grounded: does answer cite sources? does it say "not covered" when no chunks?
    has_citation = "[Source:" in answer or "p." in answer or "slide" in answer.lower()
    grounded = 8 if has_citation else (5 if chunks else 9)

    # completeness: length heuristic
    completeness = 7 if 30 < len(answer) < 3000 else 5

    overall = relevance >= 4 and grounded >= 6 and completeness >= 6 and bool(chunks)

    return {
        "relevance": round(float(relevance), 1),
        "grounded": float(grounded),
        "completeness": float(completeness),
        "citation_quality": 8 if has_citation else 4,
        "overall_satisfied": overall,
        "issues": [] if overall else ["Heuristic judge: low relevance or missing citations"],
        "feedback": "" if overall else "Try broader query terms",
    }


# ── Step 5: Refine (query expansion) ─────────────────────────────────

def refine_queries(query: str, issues: List[str], feedback: str) -> List[str]:
    """Generate 2 refined search queries to improve retrieval on next iteration."""
    if not config.GEMINI_API_KEY:
        # heuristic: add keywords from issues
        return [query + " detailed explanation", query + " definition example"]

    try:
        from llm_helper import gemini_generate, extract_json
        prompt = REFINE_QUERY_PROMPT.format(
            query=query,
            issues="; ".join(issues) if issues else "low relevance",
            feedback=feedback or "retrieve more relevant context",
        )
        raw = gemini_generate(prompt, temperature=0.7, max_tokens=300)
        raw = extract_json(raw)
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            qs = [str(x).strip() for x in parsed if str(x).strip()]
            return qs[:2]
    except Exception as e:
        print(f"[self_rag] refine query failed: {e}")

    return [query + " explained in detail", query + " with examples"]


# ── High-level loop helper ───────────────────────────────────────────

def run_self_rag_iteration(
    query: str,
    initial_chunks: List[Dict[str, Any]],
    answer: str,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Run judge on current iteration.
    Returns (should_refine: bool, judge_result: dict)
    should_refine = not satisfied and we have retries left (caller checks iter count)
    """
    judge = self_judge(query, initial_chunks, answer)
    should_refine = not judge["overall_satisfied"]
    # Also refine if any critical dimension is very low even if overall satisfied (strict)
    if judge["grounded"] < 5:
        should_refine = True
        judge["overall_satisfied"] = False
        if "grounded below 5" not in " ".join(judge["issues"]):
            judge["issues"].append("Grounded score critically low (<5) — hallucination risk")
            judge["feedback"] = "Answer not grounded in context; retry with stricter grounding."
    return should_refine, judge
