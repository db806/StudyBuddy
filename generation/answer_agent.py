"""
generation/answer_agent.py — Cited, confidence-flagged, strategy-aware answer generation (Spec 5.9) Gemini edition

Critical hallucination rule: answer ONLY from provided chunks, cite every claim.
"""
from typing import List, Dict, Any, Tuple
import config

SYSTEM_PROMPT = """You are Smart Study Buddy, a study assistant that answers ONLY from the student's uploaded material provided below.

STRICT RULES (zero tolerance for hallucination):
- Every factual claim MUST be grounded in the provided chunks. If the material does not contain the answer, say so explicitly.
- Cite sources inline after every claim using format [Source: filename — p.X or slide Y]. Example: "Photosynthesis occurs in chloroplasts [Source: biology_ch2.pdf — p.3]."
- Never invent facts, definitions, or citations. If a chunk is not cited, do not mention it.
- Do not use outside knowledge, even if you know the answer from general training.

Response style adapts to strategy:
- normal: clear, concise, well-structured answer
- simplified: shorter sentences, plainer language, avoid jargon, add a simple analogy if helpful
- worked_example: lead with a concrete worked example, then explain the concept through that example

Always end with a "Sources:" line listing each cited chunk's full citation.
"""

def _build_context(chunks: List[Dict[str, Any]]) -> str:
    blocks = []
    for c in chunks:
        meta = c.get("metadata", {})
        src = meta.get("source_file", "unknown")
        page = meta.get("page_or_slide", "?")
        stype = meta.get("source_type", "pdf")
        if stype == "pdf":
            loc = f"p.{page}"
        elif stype == "pptx":
            loc = f"slide {page}"
        else:
            loc = "image"
        topic = meta.get("topic", "") or meta.get("parent_section", "")
        blocks.append(f"--- CHUNK {c['id']} | {src} — {loc} | topic: {topic} ---\n{c['text']}\n")
    return "\n".join(blocks)


STRATEGY_INSTRUCTION = {
    "normal": "",
    "simplified": (
        "\nSTRATEGY: The student has asked about this topic before and seems confused. "
        "Simplify: use shorter sentences, plain language, avoid jargon. Add a simple analogy.\n"
    ),
    "worked_example": (
        "\nSTRATEGY: The student has asked about this topic 3+ times and is struggling. "
        "Lead with a concrete WORKED EXAMPLE that demonstrates the concept step-by-step, "
        "then explain the general principle through that example. Keep it very concrete.\n"
    ),
}

def generate_direct_answer(query: str) -> str:
    """For chitchat / no-retrieval path — direct response without grounding."""
    if not config.GEMINI_API_KEY:
        return f"Hello! I'm your Smart Study Buddy. I can answer questions grounded in your uploaded notes. You said: \"{query}\" — upload material and ask a study question to see citations!"
    try:
        from llm_helper import gemini_generate
        prompt = f"You are Smart Study Buddy, a friendly study assistant. The user said: \"{query}\". Respond briefly and helpfully (no citations needed, this is chitchat). If they ask study questions, remind them to upload material. Keep it under 80 words."
        return gemini_generate(prompt, temperature=0.6, max_tokens=250).strip()
    except Exception as e:
        return f"Hi! {e}"

def generate_answer(
    resolved_query: str,
    top_k_chunks: List[Dict[str, Any]],
    strategy: str = "normal",
    confidence_score: float = 1.0,
    client=None,
    original_query: str = None,
    refine_feedback: str = None,
    iteration: int = 0,
) -> Tuple[str, List[str]]:
    """
    Returns (answer_text, cited_chunk_ids)
    client param kept for compat but ignored; uses Gemini.
    """
    if not top_k_chunks:
        msg = (
            "I couldn't find anything in your uploaded material that answers this question. "
            "Try rephrasing or upload more material covering this topic."
        )
        return msg, []

    context = _build_context(top_k_chunks)
    strategy_note = STRATEGY_INSTRUCTION.get(strategy, "")
    confidence_note = ""
    if confidence_score < config.CONFIDENCE_THRESHOLD:
        confidence_note = (
            f"\n⚠️ LOW CONFIDENCE (score {confidence_score:.2f} < {config.CONFIDENCE_THRESHOLD}): "
            "The retrieved material may not clearly cover this question. "
            "Prepend your answer with: \"I'm not fully confident this is covered clearly in your notes — here's my best answer from what's there:\" "
            "and then answer only from the chunks.\n"
        )

    refine_note = ""
    if refine_feedback:
        refine_note = f"\n⚠️ SELF-RAG FEEDBACK (iteration {iteration}): Previous answer had issues — {refine_feedback}\nFix: Remove unsupported claims, use ONLY the new context below, and ensure every sentence is cited. If context is still weak, say so instead of hallucinating.\n"
    elif iteration > 0:
        refine_note = f"\n⚠️ SELF-RAG REFINEMENT (iteration {iteration}): Previous retrieval was weak. Use the improved context below and answer more strictly grounded.\n"

    user_prompt = f"""{strategy_note}{confidence_note}{refine_note}
Question: {resolved_query}
{f'(Original user wording: "{original_query}")' if original_query and original_query != resolved_query else ''}

Retrieved context from student's material:
{context}

Answer the question grounded strictly in the context above. Cite every claim inline as [Source: filename — p.X / slide Y].
"""

    if not config.GEMINI_API_KEY:
        fallback = _extractive_fallback(resolved_query, top_k_chunks, confidence_score)
        return fallback, [c["id"] for c in top_k_chunks]

    try:
        from llm_helper import gemini_generate
        # Combine system + user for Gemini (system_instruction handles strict rules)
        full_prompt = user_prompt
        answer = gemini_generate(
            full_prompt,
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            max_tokens=1500,
        ).strip()

        cited_ids = _extract_cited_ids(answer, top_k_chunks)
        if not cited_ids:
            cited_ids = [c["id"] for c in top_k_chunks]

        return answer, cited_ids

    except Exception as e:
        print(f"[answer_agent] Gemini generation failed: {e}")
        fallback = _extractive_fallback(resolved_query, top_k_chunks, confidence_score)
        return fallback, [c["id"] for c in top_k_chunks]


def _extract_cited_ids(answer: str, chunks: List[Dict]) -> List[str]:
    cited = []
    for c in chunks:
        src = c.get("metadata", {}).get("source_file", "")
        if src and src.lower() in answer.lower():
            cited.append(c["id"])
    return cited


def _extractive_fallback(query: str, chunks: List[Dict], confidence: float) -> str:
    prefix = ""
    if confidence < config.CONFIDENCE_THRESHOLD:
        prefix = "⚠️ I'm not fully confident this is covered clearly in your notes — here's my best answer from what's there:\n\n"
    lines = [prefix + f"Based on your uploaded material, here's what I found for: **{query}**\n"]
    for c in chunks:
        meta = c.get("metadata", {})
        src = meta.get("source_file", "?")
        page = meta.get("page_or_slide", "?")
        stype = meta.get("source_type", "pdf")
        loc = f"p.{page}" if stype == "pdf" else f"slide {page}" if stype == "pptx" else "image"
        lines.append(f"> {c['text'][:400].strip()} [Source: {src} — {loc}]\n")
    lines.append("\n*Sources listed above. For a polished answer, set GEMINI_API_KEY (free at https://aistudio.google.com/app/apikey).*")
    return "\n".join(lines)
