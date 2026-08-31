# 📚 Smart Study Buddy — RAG + Memory Agent (Gemini free tier)

**Himshikhar Hackathon 2026 · Topic: Smart Study Buddy**

An AI study companion that ingests your own material (PDFs, PPTs, images), answers questions **grounded strictly in that material** with page/slide citations, remembers what you asked to resolve follow-ups and detect confusion, and generates structured notes.

> ⚠️ **Zero-hallucination guarantee:** answers cite only retrieved chunks, confidence-flagged when retrieval is weak, and never invent facts.

**Now on FREE Gemini API — no paid key needed.**

---

## ✅ Functional Checklist (spec §2)

- [x] PDF, PPTX, and image uploads
- [x] Agentic chunking (structural + semantic Gemini pass with topic labels)
- [x] Hybrid search — dense (Chroma) + sparse (BM25) fused via RRF
- [x] Multi-query expansion (Gemini)
- [x] Query rewriting via sliding window memory (Gemini)
- [x] Reranking (Gemini LLM-score, cross-encoder fallback)
- [x] Sliding window memory (last 8 turns)
- [x] Fact memory (topic → ask-count, persists session)
- [x] Struggle detection (2nd ask → simplified, 3rd → worked example)
- [x] Cites source + page/slide on every answer
- [x] Confidence flag
- [x] Notes generation (Gemini, downloadable .md)
- [x] End-of-session "topics I struggled with" panel

---

## 🏗️ Architecture

```
PDF/PPTX/Image → loaders (Gemini Vision for images) → agentic_chunker (Gemini) → embeddings/Chroma + BM25
user query → query_rewriter (Gemini) → multi_query (Gemini) → hybrid_search (RRF)
           → rerank (Gemini) → struggle_detector (fact_memory) → answer_agent (Gemini, cited + confidence)
           → fact_memory.update + sliding_window.append
```

Notes: chunks grouped by document/section → Gemini → hierarchical markdown.

---

## 📁 Folder Structure

```
smart-study-buddy/
├── app.py
├── config.py
├── llm_helper.py              # Gemini wrapper (free tier)
├── requirements.txt
├── ingestion/loaders.py, agentic_chunker.py
├── indexing/embed.py, vector_store.py, bm25_index.py
├── retrieval/query_rewriter.py, multi_query.py, hybrid_search.py, reranker.py
├── memory/sliding_window.py, fact_memory.py, struggle_detector.py
├── generation/answer_agent.py, notes_agent.py
└── data/sessions/
```

---

## 🔑 APIs Required — FREE Gemini

| API | Env var | Required? | Used for |
|-----|---------|-----------|----------|
| **Google Gemini** | `GEMINI_API_KEY` | **Yes (FREE)** | Query rewriting, multi-query, reranking, answer generation, agentic chunking, notes, image vision, embeddings (optional) |
| **Gemini Embeddings** | `models/text-embedding-004` | Auto when `GEMINI_API_KEY` set & `EMBEDDING_PROVIDER=auto` | Free embeddings via same key |
| **Local embeddings** | (none) | Fallback | `sentence-transformers/all-MiniLM-L6-v2` (auto if no Gemini key for embeddings) |

**You asked which APIs to give — now just ONE free key:**

1. **`GEMINI_API_KEY`** — **Required for full functionality, FREE.** Get at https://aistudio.google.com/app/apikey → Create API key (no card needed). Same key handles LLM + vision + embeddings.
2. Without it, app still runs in extractive fallback mode (retrieval + cited snippets), but LLM polish needs the key.

**How to provide it:**
```bash
copy .env.example .env   # Windows
# Edit .env: GEMINI_API_KEY=AIzaSy...
```

---

## 🚀 Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
copy .env.example .env
# Edit .env: GEMINI_API_KEY=AIzaSy...
streamlit run app.py
```

Optional: install Tesseract for image OCR fallback when Gemini vision is unavailable:
- Windows: https://github.com/UB-Mannheim/tesseract/wiki

---

## 🎬 Demo Script

1. Upload a sample PDF
2. Ask a direct factual question → answer with citation
3. Ask "why though?" → resolved via sliding memory
4. Ask same topic again → simplified / worked example
5. Show sidebar "Topics I struggled with"
6. Generate notes → download .md

---

## 🧪 No-Hallucination Verification

- `generation/answer_agent.py` system prompt forbids outside knowledge.
- Confidence threshold flags low-retrieval answers.
- Every citation traceable to chunk_id → file + page/slide.

---

## 📦 Data & Privacy

- Session in-memory; export to `data/sessions/session_*.json`.
- Chroma persists to `data/chroma_db/` (gitignored).
