"""
llm_helper.py — Gemini wrapper (free tier) for all LLM calls

Provides single entry point so ingestion/retrieval/generation can stay clean.
Uses google-generativeai (Gemini). No Anthropic dependency.
"""
import re
import config

# lazy configure
_configured = False

def _ensure_configured():
    global _configured
    if _configured:
        return
    if config.GEMINI_API_KEY:
        try:
            import google.generativeai as genai
            genai.configure(api_key=config.GEMINI_API_KEY)
            _configured = True
        except Exception as e:
            print(f"[llm_helper] genai configure failed: {e}")
    else:
        _configured = True  # mark attempted

def has_key() -> bool:
    return bool(config.GEMINI_API_KEY)

def gemini_generate(
    prompt: str,
    system_instruction: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    model_name: str | None = None,
) -> str:
    """
    Text generation via Gemini. Returns stripped text or raises.
    """
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set. Get free at https://aistudio.google.com/app/apikey and add to .env")
    _ensure_configured()
    import google.generativeai as genai
    model = model_name or config.GEMINI_MODEL
    gen_kwargs = {}
    if system_instruction:
        gen_kwargs["system_instruction"] = system_instruction
    m = genai.GenerativeModel(model, **gen_kwargs) if gen_kwargs else genai.GenerativeModel(model)
    resp = m.generate_content(
        prompt,
        generation_config=genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        ),
    )
    # handle blocked / empty
    if not resp.candidates:
        raise RuntimeError(f"Gemini returned no candidates: {resp}")
    # try to get text
    try:
        text = resp.text
    except Exception:
        # fallback: assemble from parts
        parts = []
        for cand in resp.candidates:
            if cand.content and cand.content.parts:
                for p in cand.content.parts:
                    if hasattr(p, "text") and p.text:
                        parts.append(p.text)
        text = "".join(parts)
    if not text or not text.strip():
        # check finish reason
        reason = getattr(resp.candidates[0], "finish_reason", None)
        raise RuntimeError(f"Gemini returned empty text (finish_reason={reason}, prompt_feedback={getattr(resp,'prompt_feedback',None)})")
    return text.strip()

def gemini_vision(image_bytes: bytes, mime_type: str, prompt: str, max_tokens: int = 2048) -> str:
    """
    Vision call: image + text prompt → transcription/description
    """
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set")
    _ensure_configured()
    import google.generativeai as genai
    from PIL import Image
    import io
    img = Image.open(io.BytesIO(image_bytes))
    m = genai.GenerativeModel(config.GEMINI_MODEL)
    resp = m.generate_content(
        [prompt, img],
        generation_config=genai.GenerationConfig(max_output_tokens=max_tokens, temperature=0.1),
    )
    try:
        return resp.text.strip()
    except Exception:
        parts = []
        for cand in resp.candidates:
            for p in cand.content.parts:
                if hasattr(p, "text") and p.text:
                    parts.append(p.text)
        return "".join(parts).strip()

def gemini_embed(texts, task_type="retrieval_document"):
    """
    Batch embed via Gemini text-embedding-004. Returns List[List[float]]
    task_type: retrieval_document | retrieval_query | semantic_similarity etc
    """
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set for gemini embeddings")
    _ensure_configured()
    import google.generativeai as genai
    out = []
    for t in texts:
        # single embed per call (API is per-content; batch loop)
        resp = genai.embed_content(
            model=config.GEMINI_EMBED_MODEL,
            content=t,
            task_type=task_type,
        )
        # resp is dict-like: {"embedding": [...]}
        emb = resp.get("embedding") if isinstance(resp, dict) else getattr(resp, "embedding", None)
        if emb is None:
            # try dict access
            try:
                emb = resp["embedding"]
            except Exception:
                raise RuntimeError(f"Unexpected embed response: {resp}")
        out.append(list(emb))
    return out

def extract_json(text: str):
    """Strip ```json fences and return stripped text ready for json.loads"""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()
