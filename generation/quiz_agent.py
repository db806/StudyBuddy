"""
generation/quiz_agent.py — Quiz / question generation (Gemini, grounded)

Generates MCQs, short answer, and flashcards strictly from provided chunks with citations.
No hallucinations: every question must be answerable from the source chunks.
"""
import json
import re
from typing import List, Dict, Any
import config

QUIZ_PROMPT = """You are a quiz generator for a student's own study material. Create exam questions grounded STRICTLY in the material below.

Source groups (with file/page for citation):
{chunks_text}

Settings:
- Total questions: {num_questions}
- Difficulty: {difficulty} (easy = definitions/recall, medium = application, hard = analysis/synthesis)
- Mix: {mix} (e.g. MCQ + short answer). Default MCQ 70% + short answer 30% if not specified.

Instructions:
- Every question MUST be answerable ONLY from the chunks provided. Do NOT use outside knowledge.
- For MCQ: 4 options (A-D), one correct, 3 plausible distractors from same material, indicate correct letter, and give 1-line explanation + citation.
- For short answer: provide question + ideal answer (2-3 lines) + citation.
- Cite source as [Source: filename — p.X / slide Y] for each question's answer.
- Distribute questions across the different source groups if multiple groups provided.
- Return ONLY valid JSON array, no markdown. Each element:
  For MCQ: {{"type":"mcq","question":"...","options":{{"A":"...","B":"...","C":"...","D":"..."}}, "correct":"B", "explanation":"... [Source: file — p.X]", "source":"file — p.X"}}
  For short: {{"type":"short","question":"...","answer":"... [Source: file — p.X]", "source":"file — p.X"}}

No extra keys, no commentary.
"""

def _chunks_to_text(chunks: List[Dict[str, Any]]) -> str:
    # group similar to notes but flat list for quiz
    parts = []
    for c in chunks[:20]:  # cap to avoid token overflow — take most relevant 20 if many
        meta = c.get("metadata", {})
        src = meta.get("source_file", "?")
        page = meta.get("page_or_slide", "?")
        stype = meta.get("source_type", "pdf")
        loc = f"p.{page}" if stype == "pdf" else f"slide {page}" if stype == "pptx" else "image"
        topic = meta.get("topic","") or meta.get("parent_section","")
        parts.append(f"--- {src} — {loc} | topic: {topic} ---\n{c['text'][:900]}\n")
    return "\n".join(parts) if parts else "(no content)"


def generate_quiz(
    chunks: List[Dict[str, Any]],
    num_questions: int = 8,
    difficulty: str = "medium",
    mix: str = "mcq + short answer",
    client=None,
) -> List[Dict[str, Any]]:
    """
    Returns list of question dicts. Falls back to extractive quiz if no Gemini key.
    """
    if not chunks:
        return []

    if not config.GEMINI_API_KEY:
        # Extractive fallback: create simple definition questions from chunks
        fallback = []
        for i, c in enumerate(chunks[:num_questions]):
            meta = c.get("metadata", {})
            src = f"{meta.get('source_file','?')} — p.{meta.get('page_or_slide','?')}"
            topic = meta.get('topic','') or meta.get('parent_section','') or f"Topic {i+1}"
            q = f"What is the key point about '{topic}' as described in your notes?"
            ans = c['text'][:200].strip() + f" [Source: {src}]"
            fallback.append({"type":"short","question":q,"answer":ans,"source":src})
        return fallback[:num_questions]

    # Prepare text, limit to avoid overflow
    # If many chunks, sample per-topic to keep diversity
    from collections import defaultdict
    groups = defaultdict(list)
    for c in chunks:
        label = c.get("metadata",{}).get("topic") or c.get("metadata",{}).get("parent_section") or "General"
        groups[label].append(c)
    # take up to 2 per group, max 20 total
    sampled = []
    for g in groups.values():
        sampled.extend(g[:2])
        if len(sampled) >= 20:
            break
    chunks_text = _chunks_to_text(sampled)

    prompt = QUIZ_PROMPT.format(
        chunks_text=chunks_text,
        num_questions=num_questions,
        difficulty=difficulty,
        mix=mix,
    )

    try:
        from llm_helper import gemini_generate, extract_json
        raw = gemini_generate(prompt, temperature=0.7, max_tokens=3500).strip()
        raw = extract_json(raw)
        # Sometimes Gemini wraps in ```json — already stripped
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "questions" in parsed:
            parsed = parsed["questions"]
        if not isinstance(parsed, list):
            raise ValueError("Expected JSON array")
        # validate shape
        out = []
        for q in parsed[:num_questions]:
            if not isinstance(q, dict) or "question" not in q:
                continue
            out.append(q)
        return out
    except Exception as e:
        print(f"[quiz_agent] Gemini quiz failed: {e}")
        # fallback extractive
        return [
            {"type":"short","question":f"Explain: {c['text'][:80]}...","answer": c['text'][:250] + f" [Source: {c['metadata']['source_file']} — p.{c['metadata']['page_or_slide']}]","source":f"{c['metadata']['source_file']} — p.{c['metadata']['page_or_slide']}"}
            for c in chunks[:num_questions]
        ]


def quiz_to_markdown(questions: List[Dict[str, Any]]) -> str:
    """Convert question list to printable markdown."""
    lines = [f"# ❓ Quiz — {len(questions)} Questions\n", "> All questions grounded in your uploaded material. Answers cite sources.\n", "---\n"]
    for idx, q in enumerate(questions, 1):
        if q.get("type") == "mcq":
            lines.append(f"### Q{idx}. {q['question']}\n")
            opts = q.get("options", {})
            for k in ["A","B","C","D"]:
                if k in opts:
                    lines.append(f"- **{k}.** {opts[k]}")
            lines.append(f"\n<details><summary>✅ Show Answer</summary>\n\n**Correct: {q.get('correct','?')}** — {q.get('explanation','')} \n*Source: {q.get('source','')}*\n\n</details>\n")
            lines.append("---\n")
        else:
            lines.append(f"### Q{idx}. {q['question']}\n")
            lines.append(f"<details><summary>✅ Show Answer</summary>\n\n{q.get('answer','')} \n*Source: {q.get('source','')}*\n\n</details>\n")
            lines.append("---\n")
    return "\n".join(lines)


def quiz_to_json(questions: List[Dict[str, Any]]) -> str:
    return json.dumps(questions, indent=2, ensure_ascii=False)
