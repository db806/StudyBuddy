"""
ingestion/agentic_chunker.py — Agentic chunking (structural + semantic LLM pass)

Spec 5.2:
  1) Structural pass (cheap, no LLM)  — split by page/slide + header boundaries
  2) Semantic pass (one LLM call per structural section) — split into conceptual chunks + topic label

Each final chunk keeps traceability: source_file, source_type, page_or_slide, parent_section, topic
"""
import json
import re
import uuid
from dataclasses import dataclass, field, asdict
from typing import List, Optional

from .loaders import RawSection
import config


@dataclass
class Chunk:
    id: str
    source_file: str
    source_type: str  # pdf | pptx | image
    page_or_slide: int
    text: str
    parent_section: str
    topic: str = ""           # 1-line topic label from LLM
    embedding: Optional[list] = None
    bm25_tokens: Optional[list] = None

    def to_dict(self):
        d = asdict(self)
        return d

    def citation(self) -> str:
        if self.source_type == "pdf":
            return f"{self.source_file} — p.{self.page_or_slide}"
        elif self.source_type == "pptx":
            return f"{self.source_file} — slide {self.page_or_slide}"
        else:
            return f"{self.source_file} — image"


# ── Structural pass ──────────────────────────────────────────────────
HEADER_RE = re.compile(r"^(#{1,6}\s+|\d+(\.\d+)*\s+[A-Z]|CHAPTER|SECTION|Unit\s+\d+)", re.IGNORECASE)

def structural_split(sections: List[RawSection]) -> List[RawSection]:
    out: List[RawSection] = []
    for sec in sections:
        if len(sec.text) < 800:
            out.append(sec)
            continue
        lines = sec.text.split("\n")
        current_buf: List[str] = []
        current_header = sec.parent_section
        for line in lines:
            stripped = line.strip()
            is_header = bool(HEADER_RE.match(stripped)) and 3 < len(stripped) < 120
            if is_header and current_buf:
                txt = "\n".join(current_buf).strip()
                if txt:
                    out.append(RawSection(
                        text=txt, source_file=sec.source_file,
                        source_type=sec.source_type, page_or_slide=sec.page_or_slide,
                        parent_section=current_header,
                    ))
                current_buf = [line]
                current_header = stripped[:80]
            else:
                current_buf.append(line)
        txt = "\n".join(current_buf).strip()
        if txt:
            out.append(RawSection(
                text=txt, source_file=sec.source_file,
                source_type=sec.source_type, page_or_slide=sec.page_or_slide,
                parent_section=current_header,
            ))
    return out


# ── Semantic pass (Gemini) ──────────────────────────────────────────
SEMANTIC_PROMPT = """You are a study-material chunker. Given a section of a document, split it into self-contained conceptual chunks.

Rules:
- Each chunk = ONE idea / definition / theorem / example / procedure.
- Keep chunks 80-350 words. Merge tiny fragments, split overly long ideas.
- Preserve original wording — do not paraphrase.
- For each chunk return: "text" (exact substring from input) and "topic" (3-6 word label, e.g. "Photosynthesis light reactions").

Input section (from {source_file} {parent_section}):

<<<SECTION
{section_text}
SECTION>>>

Return ONLY valid JSON: a list of objects like [{{"topic": "...", "text": "..."}}, ...]
No markdown, no commentary.
"""

def _call_llm_for_chunking(client, section_text: str, source_file: str, parent_section: str) -> Optional[list]:
    # client param kept for backward compat but ignored — uses Gemini via llm_helper
    if not config.GEMINI_API_KEY:
        return None
    try:
        from llm_helper import gemini_generate, extract_json
        prompt = SEMANTIC_PROMPT.format(
            section_text=section_text[:config.MAX_CHARS_PER_STRUCTURAL_SECTION],
            source_file=source_file,
            parent_section=parent_section,
        )
        raw = gemini_generate(prompt, temperature=0, max_tokens=3000)
        raw = extract_json(raw)
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "chunks" in parsed:
            parsed = parsed["chunks"]
        return parsed if isinstance(parsed, list) else None
    except Exception as e:
        print(f"[agentic_chunker] Gemini semantic split failed: {e}")
        return None


def semantic_split(
    structural_sections: List[RawSection],
    client=None,
) -> List[Chunk]:
    chunks: List[Chunk] = []

    for sec in structural_sections:
        if not config.ENABLE_SEMANTIC_CHUNKING or not config.GEMINI_API_KEY:
            # also fallback if client is None and no key
            chunks.append(Chunk(
                id=str(uuid.uuid4())[:8],
                source_file=sec.source_file, source_type=sec.source_type,
                page_or_slide=sec.page_or_slide, text=sec.text.strip(),
                parent_section=sec.parent_section,
                topic=sec.parent_section or sec.text[:40].strip(),
            ))
            continue

        result = _call_llm_for_chunking(client, sec.text, sec.source_file, sec.parent_section)
        if not result:
            chunks.append(Chunk(
                id=str(uuid.uuid4())[:8],
                source_file=sec.source_file, source_type=sec.source_type,
                page_or_slide=sec.page_or_slide, text=sec.text.strip(),
                parent_section=sec.parent_section,
                topic=sec.parent_section or "General",
            ))
            continue

        for item in result:
            txt = (item.get("text") or "").strip()
            topic = (item.get("topic") or sec.parent_section or "General").strip()
            if not txt or len(txt) < 20:
                continue
            chunks.append(Chunk(
                id=str(uuid.uuid4())[:8],
                source_file=sec.source_file, source_type=sec.source_type,
                page_or_slide=sec.page_or_slide, text=txt,
                parent_section=sec.parent_section,
                topic=topic,
            ))

    seen = set()
    deduped: List[Chunk] = []
    for c in chunks:
        key = c.text[:80]
        if key not in seen:
            seen.add(key)
            deduped.append(c)

    return deduped


def chunk_documents(sections: List[RawSection], client=None) -> List[Chunk]:
    """Full pipeline: structural → semantic → List[Chunk]"""
    structural = structural_split(sections)
    return semantic_split(structural, client=client)
