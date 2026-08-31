"""
ingestion/loaders.py — PDF, PPTX, Image loaders → raw text + metadata

Each loader returns: List[RawSection]
  RawSection = { text, source_file, source_type, page_or_slide, parent_section }
"""
import io
import re
from dataclasses import dataclass
from typing import List, Optional

# ── Data shape ───────────────────────────────────────────────────────
@dataclass
class RawSection:
    text: str
    source_file: str
    source_type: str  # pdf | pptx | image
    page_or_slide: int
    parent_section: str = ""  # filled by chunker / header detection

    def to_dict(self):
        return {
            "text": self.text,
            "source_file": self.source_file,
            "source_type": self.source_type,
            "page_or_slide": self.page_or_slide,
            "parent_section": self.parent_section,
        }


# ── PDF loader ──────────────────────────────────────────────────────
def load_pdf(file_bytes: bytes, filename: str) -> List[RawSection]:
    """Extract text per page using pdfplumber, fallback PyPDF2."""
    sections: List[RawSection] = []
    text_per_page = []

    # Try pdfplumber first
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for i, page in enumerate(pdf.pages):
                txt = page.extract_text() or ""
                txt = txt.strip()
                if txt:
                    text_per_page.append((i + 1, txt))
        if not text_per_page:
            raise ValueError("pdfplumber returned no text")
    except Exception as e:
        # Fallback PyPDF2
        try:
            from PyPDF2 import PdfReader
            text_per_page = []
            reader = PdfReader(io.BytesIO(file_bytes))
            for i, page in enumerate(reader.pages):
                txt = (page.extract_text() or "").strip()
                if txt:
                    text_per_page.append((i + 1, txt))
        except Exception as e2:
            raise RuntimeError(f"PDF extraction failed (pdfplumber: {e}, PyPDF2: {e2})")

    for page_num, txt in text_per_page:
        sections.append(RawSection(
            text=txt,
            source_file=filename,
            source_type="pdf",
            page_or_slide=page_num,
            parent_section=f"Page {page_num}",
        ))
    return sections


# ── PPTX loader ─────────────────────────────────────────────────────
def load_pptx(file_bytes: bytes, filename: str) -> List[RawSection]:
    from pptx import Presentation
    prs = Presentation(io.BytesIO(file_bytes))
    sections: List[RawSection] = []

    for idx, slide in enumerate(prs.slides, start=1):
        parts = []
        # visible text
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    t = "".join(run.text for run in para.runs).strip()
                    if t:
                        parts.append(t)
            # tables
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        ct = cell.text.strip()
                        if ct:
                            parts.append(ct)
        # speaker notes
        try:
            if slide.notes_slide and slide.notes_slide.notes_text_frame:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    parts.append(f"[Speaker Notes] {notes}")
        except Exception:
            pass

        text = "\n".join(parts).strip()
        if text:
            sections.append(RawSection(
                text=text,
                source_file=filename,
                source_type="pptx",
                page_or_slide=idx,
                parent_section=f"Slide {idx}",
            ))
    return sections


# ── Image loader ────────────────────────────────────────────────────
def load_image(file_bytes: bytes, filename: str, gemini_client=None) -> List[RawSection]:
    """
    Image → text.
    Strategy: Try Gemini Vision if GEMINI_API_KEY set (best for handwriting/diagrams),
    then pytesseract OCR as fallback.
    gemini_client param is kept for backward compat but ignored — uses llm_helper.
    """
    text = ""

    # 1. Gemini Vision (preferred, free)
    try:
        import config
        if config.GEMINI_API_KEY:
            from llm_helper import gemini_vision
            ext = filename.lower().split(".")[-1]
            mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
                     "webp": "image/webp", "gif": "image/gif"}.get(ext, "image/png")
            prompt = "Transcribe ALL text visible in this image exactly. If there are diagrams, describe them concisely. Preserve structure with line breaks. Do not add commentary."
            text = gemini_vision(file_bytes, mime, prompt, max_tokens=2048).strip()
    except Exception as e:
        print(f"[image loader] Gemini vision failed: {e}, falling back to OCR")

    # 2. OCR fallback
    if not text:
        try:
            from PIL import Image
            import pytesseract
            img = Image.open(io.BytesIO(file_bytes))
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            text = pytesseract.image_to_string(img).strip()
        except Exception as e:
            raise RuntimeError(
                f"Image OCR failed and no Gemini key available. "
                f"Install Tesseract (https://github.com/tesseract-ocr/tesseract) "
                f"or set GEMINI_API_KEY for vision (free at https://aistudio.google.com/app/apikey). Error: {e}"
            )

    if not text:
        text = "[Image contained no extractable text]"

    return [RawSection(
        text=text,
        source_file=filename,
        source_type="image",
        page_or_slide=1,
        parent_section="Image",
    )]


# ── Dispatcher ──────────────────────────────────────────────────────
def load_file(file_bytes: bytes, filename: str, gemini_client=None, anthropic_client=None) -> List[RawSection]:
    # keep anthropic_client alias for backward compat with old app.py calls
    _client = gemini_client or anthropic_client
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext == "pdf":
        return load_pdf(file_bytes, filename)
    elif ext in ("pptx", "ppt"):
        return load_pptx(file_bytes, filename)
    elif ext in ("png", "jpg", "jpeg", "webp", "gif", "bmp", "tiff"):
        return load_image(file_bytes, filename, gemini_client=_client)
    else:
        raise ValueError(f"Unsupported file type: {ext} (file: {filename})")


def detect_headers(text: str) -> List[str]:
    """Cheap header detection: lines that look like headings."""
    headers = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        if re.match(r"^#{1,6}\s+", s) or re.match(r"^\d+(\.\d+)*\s+[A-Z]", s) or (s.isupper() and 3 < len(s) < 80):
            headers.append(s)
    return headers
