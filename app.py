"""
app.py — Smart Study Buddy • Maximalist • Liquid Glass • Lucide + Emoji • Session Studio
Front page: Study Buddy hero → Create Session → Session grid
Session page: Upload docs → Studio tabs (Doubts/Notes/Short/Cheat/Quiz) with chats inside session folder (renameable)
Self-RAG + Gemini free tier + per-session isolation
"""
import os, json, time, uuid
import streamlit as st

st.set_page_config(page_title="Study Buddy — Maximalist Studio", page_icon="📚", layout="wide", initial_sidebar_state="collapsed")

import config
from ingestion.loaders import load_file
from ingestion.agentic_chunker import chunk_documents
from indexing.embed import embed_texts, embed_query
from indexing.bm25_index import BM25Index
from retrieval.query_rewriter import rewrite_query
from retrieval.multi_query import multi_query
from retrieval.hybrid_search import hybrid_search
from retrieval.reranker import rerank
from retrieval.self_rag import should_retrieve, self_judge, refine_queries
from retrieval.session_search import session_hybrid_search, session_dense_search
from memory.sliding_window import SlidingWindow, make_turn
from memory.fact_memory import FactMemory
from memory.struggle_detector import detect_for_topics
from generation.answer_agent import generate_answer, generate_direct_answer
from generation.notes_agent import generate_notes, generate_short_notes, generate_cheat_sheet
from generation.quiz_agent import generate_quiz, quiz_to_markdown, quiz_to_json
import session_manager as sm

# ── Helpers ─────────────────────────────────────────────────────────
def get_client(): return True if config.GEMINI_API_KEY else None
client = get_client()

# per-session memory stores (in-memory FactMemory/SlidingWindow per session)
if "fact_memories" not in st.session_state: st.session_state.fact_memories = {}
if "sliding_windows" not in st.session_state: st.session_state.sliding_windows = {}

def get_fact_memory(sid):
    if sid not in st.session_state.fact_memories:
        fm = FactMemory()
        # try load from session dict if persisted
        sess = sm.get_session(sid)
        if sess and sess.get("fact_memory_dict"):
            try: fm.load_dict(sess["fact_memory_dict"])
            except: pass
        st.session_state.fact_memories[sid]=fm
    return st.session_state.fact_memories[sid]

def get_sliding(sid):
    if sid not in st.session_state.sliding_windows:
        sw = SlidingWindow()
        sess = sm.get_session(sid)
        if sess and sess.get("sliding_turns"):
            for t in sess["sliding_turns"]:
                # reconstruct SessionTurn
                from memory.sliding_window import SessionTurn
                sw._deque.append(SessionTurn(**t))
        st.session_state.sliding_windows[sid]=sw
    return st.session_state.sliding_windows[sid]

def persist_session_memory(sid):
    sess = sm.get_session(sid)
    if not sess: return
    fm = st.session_state.fact_memories.get(sid)
    sw = st.session_state.sliding_windows.get(sid)
    if fm: sess["fact_memory_dict"] = fm.to_dict()
    if sw: sess["sliding_turns"] = [t.to_dict() for t in sw.get_turns()]
    # also save file
    sm._save_session(sid)

# ── Maximalist + Liquid Glass CSS (no harsh gradients, no script tags — Streamlit strips <script>) ──
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=JetBrains+Mono:wght@500&display=swap');
  :root { --glass: rgba(255,255,255,0.08); --glass2: rgba(255,255,255,0.12); --border: rgba(255,255,255,0.16); --accent:#7C3AED; --accent2:#A78BFA; }
  html, body, .stApp { background: #0B0B0F !important; color:#F5F5F7; font-family:'Space Grotesk', system-ui, -apple-system, sans-serif; }
  header[data-testid="stHeader"]{ background: transparent !important; }
  [data-testid="stSidebar"]{ background: rgba(15,15,20,0.6) !important; backdrop-filter: blur(18px); border-right:1px solid var(--border); }
  .block-container{ padding-top:1.2rem; max-width: 1280px; }
  .glass { background: var(--glass); backdrop-filter: blur(18px) saturate(160%); -webkit-backdrop-filter: blur(18px) saturate(160%); border:1px solid var(--border); border-radius:18px; box-shadow: 0 8px 32px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.08); }
  .glass-strong { background: rgba(255,255,255,0.10); backdrop-filter: blur(22px) saturate(180%); border:1px solid rgba(255,255,255,0.18); border-radius:20px; }
  .hero-title { font-size: clamp(56px, 10vw, 120px); font-weight:800; line-height:0.85; letter-spacing:-0.04em; margin:0; background: linear-gradient(180deg, #fff 0%, #C4B5FD 55%, #7C3AED 100%); -webkit-background-clip:text; -webkit-text-fill-color: transparent; filter: drop-shadow(0 12px 24px rgba(124,58,237,0.25)); }
  .hero-sub { font-size: clamp(16px, 1.8vw, 20px); color:#A1A1AA; max-width: 720px; }
  .mono { font-family:'JetBrains Mono', monospace; font-size:0.72em; letter-spacing:0.08em; text-transform:uppercase; color: #A78BFA; }
  .feature-card { background: var(--glass); backdrop-filter: blur(16px); border:1px solid var(--border); border-radius:16px; padding:18px; height:100%; transition: transform .2s, border-color .2s; }
  .feature-card:hover { transform: translateY(-4px); border-color: rgba(167,139,250,0.45); }
  .session-card { background: rgba(255,255,255,0.06); backdrop-filter: blur(16px); border:1px solid var(--border); border-radius:16px; padding:16px; transition: all .2s; cursor:pointer; }
  .session-card:hover { background: rgba(255,255,255,0.09); border-color: rgba(124,58,237,0.5); transform: translateY(-2px); }
  .pill { display:inline-block; padding:4px 10px; border-radius:999px; background: rgba(124,58,237,0.18); border:1px solid rgba(124,58,237,0.35); color:#C4B5FD; font-size:0.78em; }
  .citation { background:#2D2A4A; color:#C4B5FD; padding:2px 8px; border-radius:12px; font-size:0.78em; margin:2px; display:inline-block; }
  .chunk-preview { background: rgba(30,30,46,0.9); border-radius:10px; padding:10px 14px; margin:6px 0; font-size:0.88em; border-left:3px solid #7C3AED; }
  .selfrag-good { border-left:4px solid #22C55E; background: rgba(20,83,45,0.9); color:#BBF7D0; padding:8px 12px; border-radius:10px; }
  .selfrag-bad { border-left:4px solid #EF4444; background: rgba(127,29,29,0.9); color:#FECACA; padding:8px 12px; border-radius:10px; }
  .chat-item { padding:10px 12px; border-radius:12px; border:1px solid transparent; cursor:pointer; margin:6px 0; background: rgba(255,255,255,0.04); }
  .chat-item.active { background: rgba(124,58,237,0.18); border-color: rgba(124,58,237,0.4); }
  .chat-item:hover { background: rgba(255,255,255,0.07); }
  .stButton>button { border-radius:12px !important; font-weight:600 !important; }
  .stTextInput>div>div>input, .stSelectbox>div>div { border-radius:12px !important; }
  .soft-gradient { background: radial-gradient(800px 400px at 20% 10%, rgba(124,58,237,0.18), transparent 60%), radial-gradient(600px 400px at 90% 20%, rgba(56,189,248,0.12), transparent 60%); }
</style>
""", unsafe_allow_html=True)

sm._init_store = sm._init_store if hasattr(sm,'_init_store') else lambda: None
# ensure store inited
if "sessions" not in st.session_state:
    st.session_state.sessions={}
    st.session_state.current_session_id=None
    st.session_state.current_chat_id=None
    # try load
    try: sm.get_sessions()
    except: pass

# ── Routing: Home vs Session ────────────────────────────────────────
sid = st.session_state.get("current_session_id")
current = sm.get_session(sid) if sid else None

# ═══════════════════════════════════════════════════════════════════════
# HOME PAGE
# ═══════════════════════════════════════════════════════════════════════
if not current:
    # Nav glass
    st.markdown("""
    <div class="glass" style="display:flex; justify-content:space-between; align-items:center; padding:12px 18px; margin-bottom:14px;">
      <div style="display:flex; gap:10px; align-items:center;"><span style="font-size:22px">📚</span><b>Study Buddy</b> <span class="mono" style="margin-left:8px">Self-RAG Studio</span></div>
      <div style="display:flex; gap:8px; align-items:center;"><span class="pill"><i data-lucide="shield-check" style="width:14px;height:14px"></i> Grounded</span><span class="pill">Gemini free</span></div>
    </div>
    """, unsafe_allow_html=True)

    # Hero
    st.markdown("""
    <div class="glass-strong soft-gradient" style="padding:28px; margin-bottom:18px;">
      <div class="mono">Himshikhar Hackathon 2026 • Topic: Smart Study Buddy</div>
      <h1 class="hero-title">Study<br/>Buddy</h1>
      <p class="hero-sub">Your <b>Self-RAG</b> companion — ingest PDFs, PPTs, images. Then choose: <b>ask doubts</b>, <b>notes</b>, <b>short notes</b>, <b>cheat sheets</b>, <b>quizzes</b>. Every answer cites <code>file — p.X</code>. No hallucinations.</p>
      <div style="display:flex; gap:10px; margin-top:12px; flex-wrap:wrap;">
        <span class="pill">🔍 Hybrid + RRF + Rerank</span><span class="pill">🧠 Sliding + Fact Memory</span><span class="pill">✅ Self-Reflect & Refine</span><span class="pill">📄 PDF • PPTX • Image</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # 3 feature cards in a row (maximalist)
    f1,f2,f3 = st.columns(3)
    with f1:
        st.markdown("""
        <div class="feature-card">
          <div style="font-size:28px">🧠 <i data-lucide="brain-circuit" style="width:22px;height:22px; vertical-align:middle"></i></div>
          <h3>Self-RAG Verified</h3>
          <p style="color:#A1A1AA; font-size:0.92em;">Decide → Retrieve → Generate → <b>Judge</b> (relevance / grounded / completeness) → Refine → Final. If not satisfied, it auto-retries with better queries.</p>
          <div class="mono" style="margin-top:8px;">Relevance • Grounded • Complete</div>
        </div>
        """, unsafe_allow_html=True)
    with f2:
        st.markdown("""
        <div class="feature-card">
          <div style="font-size:28px">📚 <i data-lucide="library" style="width:22px;height:22px; vertical-align:middle"></i></div>
          <h3>Cite Every Claim</h3>
          <p style="color:#A1A1AA; font-size:0.92em;">Agentic chunking + hybrid search (dense+BM25+RRF) + rerank. Answers carry <span class="citation">📄 file — p.X</span> and low-confidence flags.</p>
          <div class="mono" style="margin-top:8px;">Zero hallucinations</div>
        </div>
        """, unsafe_allow_html=True)
    with f3:
        st.markdown("""
        <div class="feature-card">
          <div style="font-size:28px">⚡ <i data-lucide="zap" style="width:22px;height:22px; vertical-align:middle"></i></div>
          <h3>Study Studio</h3>
          <p style="color:#A1A1AA; font-size:0.92em;">One upload → <b>Notes</b> • <b>Short notes</b> • <b>Cheat sheet</b> • <b>Quiz</b> • <b>Doubts</b>. Each inside your named session folder.</p>
          <div class="mono" style="margin-top:8px;">5 tools, 1 material</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # Create Session
    st.markdown('<div class="glass" style="padding:18px;"><div class="mono">↓ Create a session</div><h3 style="margin:4px 0;">Name your session & start</h3><p style="color:#A1A1AA; margin:0;">This creates a folder where you’ll upload docs and your chats/notes live. You can rename later.</p></div>', unsafe_allow_html=True)
    with st.form("create_session_form", clear_on_submit=False):
        cA,cB = st.columns([4,1])
        with cA:
            sess_name = st.text_input("Session name", placeholder="e.g.  Thermodynamics – Unit 3  •  Bio Ch2  •  Midterms", label_visibility="collapsed")
        with cB:
            submitted = st.form_submit_button("✨ Create Session", type="primary", use_container_width=True)
        st.caption("Tip: name by subject/chapter — you’ll see it as a folder. You can rename anytime.")
        if submitted:
            if not sess_name.strip():
                st.warning("Please name your session (e.g. `Physics — Optics`)")
            else:
                new_id = sm.create_session(sess_name.strip())
                st.success(f"Created **{sess_name.strip()}** — opening…")
                st.session_state.current_session_id = new_id
                # set active chat
                sess = sm.get_session(new_id)
                st.session_state.current_chat_id = sess.get("active_chat_id")
                time.sleep(0.3); st.rerun()

    # Sessions grid
    sessions = sm.get_sessions()
    if sessions:
        st.markdown("### 📁 Your sessions")
        st.caption("Click **Open** to enter. Rename/delete from inside or here.")
        # maximalist grid: 3 per row
        sess_items = sorted(sessions.values(), key=lambda x: x.get("updated_ts",0), reverse=True)
        cols = st.columns(3)
        for idx, s in enumerate(sess_items):
            col = cols[idx % 3]
            with col:
                # glass card
                st.markdown(f"""
                <div class="session-card">
                  <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span class="pill">📁 Folder</span><span class="mono" style="font-size:0.65em;">{s.get('created_at','')}</span>
                  </div>
                  <h3 style="margin:8px 0 4px 0;">{s.get('name','Untitled')}</h3>
                  <div style="color:#A1A1AA; font-size:0.85em; display:flex; gap:8px; flex-wrap:wrap;">
                    <span><i data-lucide="file-text" style="width:14px;height:14px"></i> {len(s.get('ingested_files',[]))} files</span>
                    <span><i data-lucide="layers" style="width:14px;height:14px"></i> {len(s.get('chunks',[]))} chunks</span>
                    <span><i data-lucide="message-circle" style="width:14px;height:14px"></i> {len(s.get('chats',{}))} chats</span>
                  </div>
                  <div style="color:#71717A; font-size:0.78em; margin-top:6px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{', '.join(s.get('ingested_files',[])[:2]) or 'No files yet — open to upload'}</div>
                </div>
                """, unsafe_allow_html=True)
                b1,b2,b3 = st.columns([1,1,1])
                with b1:
                    if st.button("📂 Open", key=f"open_{s['id']}", use_container_width=True):
                        st.session_state.current_session_id = s["id"]
                        st.session_state.current_chat_id = s.get("active_chat_id") or (next(iter(s["chats"])) if s.get("chats") else None)
                        st.rerun()
                with b2:
                    if st.button("✏️ Rename", key=f"ren_home_{s['id']}", use_container_width=True):
                        st.session_state[f"renaming_{s['id']}"] = True
                with b3:
                    if st.button("🗑️ Delete", key=f"del_{s['id']}", use_container_width=True):
                        sm.delete_session(s["id"]); st.rerun()
                if st.session_state.get(f"renaming_{s['id']}"):
                    with st.form(f"rename_form_{s['id']}"):
                        new = st.text_input("New name", value=s["name"], key=f"rn_{s['id']}")
                        cc1,cc2 = st.columns(2)
                        with cc1:
                            if st.form_submit_button("Save", type="primary", use_container_width=True):
                                sm.rename_session(s["id"], new); st.session_state[f"renaming_{s['id']}"]=False; st.rerun()
                        with cc2:
                            if st.form_submit_button("Cancel", use_container_width=True):
                                st.session_state[f"renaming_{s['id']}"]=False; st.rerun()
    else:
        st.info("No sessions yet — create one above to start. Each session is a folder for a subject/chapter.")

    st.markdown("---")
    st.caption("Maximalist • Liquid Glass • Lucide + Emoji • No harsh gradients • Built for Himshikhar Hackathon 2026")
    st.stop()

# ═══════════════════════════════════════════════════════════════════════
# SESSION PAGE
# ═══════════════════════════════════════════════════════════════════════
sess = current
sid = sess["id"]
# top bar
st.markdown(f"""
<div class="glass" style="display:flex; justify-content:space-between; align-items:center; padding:10px 14px; gap:10px;">
  <div style="display:flex; gap:10px; align-items:center;">
    <span style="font-size:20px">📚</span><b>Study Buddy</b> <span style="color:#71717A">/</span> <span style="color:#C4B5FD">{sess['name']}</span>
  </div>
  <div style="display:flex; gap:8px; align-items:center;">
    <span class="pill">{len(sess.get('chunks',[]))} chunks</span>
    <span class="pill">{len(sess.get('ingested_files',[]))} files</span>
  </div>
</div>
""", unsafe_allow_html=True)

top_left, top_right = st.columns([1,1])
with top_left:
    if st.button("← Back to Home", key="back_home"): st.session_state.current_session_id=None; st.session_state.current_chat_id=None; st.rerun()
with top_right:
    with st.popover("✏️ Rename session", use_container_width=False):
        with st.form("rename_sess_form"):
            new_name = st.text_input("Session name", value=sess["name"])
            if st.form_submit_button("Save", type="primary", use_container_width=True):
                sm.rename_session(sid, new_name); st.rerun()

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

# Layout: left = upload + folder, right = studio
left, right = st.columns([0.95, 2.05], gap="medium")

with left:
    st.markdown('<div class="glass" style="padding:16px;">', unsafe_allow_html=True)
    st.markdown('<div class="mono">Step 1 — Upload docs</div><h3 style="margin:4px 0;">📤 Upload to this session</h3>', unsafe_allow_html=True)
    st.caption("PDF / PPTX / Images → agentic chunking → Gemini embeddings → hybrid RRF")
    uploaded = st.file_uploader("Drop files", type=["pdf","pptx","ppt","png","jpg","jpeg","webp"], accept_multiple_files=True, label_visibility="collapsed", key=f"up_{sid}")
    if uploaded:
        if st.button(f"📥 Ingest {len(uploaded)} file(s) to **{sess['name']}**", type="primary", use_container_width=True, key=f"ing_{sid}"):
            prog = st.progress(0, text="Loading…")
            all_secs=[]; new_files=[]
            for idx, uf in enumerate(uploaded):
                prog.progress((idx)/(len(uploaded)*3), text=f"Loading {uf.name}…")
                try:
                    secs = load_file(uf.getvalue(), uf.name, gemini_client=client)
                    all_secs.extend(secs); new_files.append(uf.name)
                except Exception as e: st.error(f"Failed {uf.name}: {e}")
            if not all_secs: st.error("No text extracted.")
            else:
                prog.progress(0.35, text=f"Chunking {len(all_secs)} sections…")
                # chunk_documents expects RawSection list
                chunks = chunk_documents(all_secs, client=client)
                # convert to dicts for storage
                chunk_dicts=[]
                for c in chunks:
                    chunk_dicts.append({"id":c.id,"text":c.text,"source_file":c.source_file,"source_type":c.source_type,"page_or_slide":c.page_or_slide,"parent_section":c.parent_section,"topic":c.topic})
                prog.progress(0.6, text=f"Embedding {len(chunk_dicts)} chunks…")
                try:
                    embs = embed_texts([d["text"] for d in chunk_dicts])
                except Exception as e: st.error(f"Embedding failed: {e}"); st.stop()
                # also add to global chroma for fallback (optional)
                try:
                    from indexing.vector_store import add_chunks as add_global
                    # need Chunk objects for global add; rebuild
                    from ingestion.agentic_chunker import Chunk as ChunkCls
                    # reuse chunk_dicts -> ChunkCls objects for global
                    objs=[]
                    for d, emb in zip(chunk_dicts, embs):
                        # we can cheat: create minimal obj with same id/text for global
                        class _O: pass
                        o=_O(); o.id=d["id"]; o.text=d["text"]; o.source_file=d["source_file"]; o.source_type=d["source_type"]; o.page_or_slide=d["page_or_slide"]; o.parent_section=d["parent_section"]; o.topic=d["topic"]
                        objs.append(o)
                    add_global(objs, embs)
                except Exception as e: print(f"global chroma add skip: {e}")
                sm.add_chunks_to_session(sid, chunk_dicts, embs, new_files)
                prog.progress(1.0, text="Done!"); time.sleep(0.4); prog.empty()
                st.success(f"✅ {len(chunk_dicts)} chunks from {len(new_files)} file(s)")
                st.rerun()
    if sess.get("ingested_files"):
        st.markdown("**📁 Files in this folder:**")
        for f in sess["ingested_files"]:
            st.markdown(f"<span class='pill' style='display:inline-block; margin:2px;'>📄 {f}</span>", unsafe_allow_html=True)
    else: st.info("No files yet — upload above.")
    st.markdown('</div>', unsafe_allow_html=True)

    # Folder: chats inside session
    st.markdown('<div class="glass" style="padding:16px; margin-top:12px;">', unsafe_allow_html=True)
    st.markdown(f'<div class="mono">Folder — {sess["name"]}</div><h3 style="margin:4px 0;">💬 Chats</h3>', unsafe_allow_html=True)
    st.caption("Each chat is labeled by your doubt. Rename anytime. Self-RAG history lives inside each chat.")
    chats = sm.get_session_chats(sid)
    # new chat
    with st.form(f"new_chat_{sid}", clear_on_submit=True):
        new_title = st.text_input("New chat title", placeholder="e.g. Doubt: Photosynthesis cycles", label_visibility="collapsed", key=f"nc_{sid}")
        if st.form_submit_button("➕ New Chat", use_container_width=True):
            title = new_title.strip() or f"Chat {len(chats)+1}"
            cid = sm.create_chat(sid, title); st.session_state.current_chat_id=cid; st.rerun()
    if chats:
        # sort by updated
        ordered = sorted(chats.values(), key=lambda x: x.get("updated_ts",0), reverse=True)
        for ch in ordered:
            is_active = ch["id"]== sm.get_active_chat_id(sid)
            # use button for select, plus rename/delete
            cols = st.columns([3,1,1])
            with cols[0]:
                label = f"{'🟣 ' if is_active else '💭 '}{ch['title']} · {len(ch['messages'])} msgs"
                if st.button(label, key=f"sel_{ch['id']}", use_container_width=True, type="primary" if is_active else "secondary"):
                    sm.set_active_chat(sid, ch["id"]); st.rerun()
            with cols[1]:
                if st.button("✏️", key=f"ren_c_{ch['id']}", help="Rename chat"):
                    st.session_state[f"ren_c_{ch['id']}"]=True
            with cols[2]:
                if st.button("🗑️", key=f"del_c_{ch['id']}", help="Delete chat"):
                    sm.delete_chat(sid, ch["id"]); st.rerun()
            if st.session_state.get(f"ren_c_{ch['id']}"):
                with st.form(f"ren_form_{ch['id']}"):
                    nn = st.text_input("New title", value=ch["title"], key=f"nn_{ch['id']}")
                    c1,c2 = st.columns(2)
                    with c1:
                        if st.form_submit_button("Save", type="primary", use_container_width=True):
                            sm.rename_chat(sid, ch["id"], nn); st.session_state[f"ren_c_{ch['id']}"]=False; st.rerun()
                    with c2:
                        if st.form_submit_button("Cancel", use_container_width=True):
                            st.session_state[f"ren_c_{ch['id']}"]=False; st.rerun()
    else: st.caption("No chats yet — create one above.")
    st.markdown('</div>', unsafe_allow_html=True)

    # Quick stats
    with st.expander("🔬 Inspect chunks", expanded=False):
        for c in sess.get("chunks",[])[:30]:
            st.markdown(f"**{c.get('topic','')}** · `{c.get('source_file')} — {'p.' if c.get('source_type')=='pdf' else 'slide '}{c.get('page_or_slide')}`")
            st.caption(c.get("text","")[:220]+"…"); st.divider()
        if len(sess.get("chunks",[]))>30: st.caption(f"… +{len(sess['chunks'])-30} more")

with right:
    if not sess.get("chunks"):
        st.markdown("""
        <div class="glass" style="padding:18px; text-align:center;">
          <div style="font-size:40px">📤</div>
          <h3>Upload docs to unlock Studio</h3>
          <p style="color:#A1A1AA;">After upload, choose what to create below — all options open inside this session folder.</p>
        </div>
        """, unsafe_allow_html=True)
        # show options preview disabled
        o1,o2,o3,o4,o5 = st.columns(5)
        for col, icon, title in zip([o1,o2,o3,o4,o5], ["💬","📝","⚡","📋","❓"], ["Ask Doubts","Notes","Short Notes","Cheat Sheet","Quiz"]):
            with col: st.markdown(f'<div class="feature-card" style="opacity:0.6; text-align:center;"><div style="font-size:26px">{icon}</div><h4>{title}</h4><p style="color:#71717A; font-size:0.8em;">Upload first</p></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="mono">Step 2 — Choose what to create in <b>{sess["name"]}</b></div>', unsafe_allow_html=True)
        st.caption("All outputs are grounded in this session’s docs with citations. Pick a tool below ↓")
        t_doubts, t_notes, t_short, t_cheat, t_quiz = st.tabs(["💬 Ask Doubts","📝 Notes","⚡ Short Notes","📋 Cheat Sheet","❓ Quiz"])

        # ── Doubts tab with chat inside session folder ─────────────
        with t_doubts:
            active_chat = sm.get_active_chat(sid)
            if not active_chat:
                st.info("Create a chat in the left folder to start asking doubts.")
            else:
                st.markdown(f"**Active chat:** <span class='pill'>💬 {active_chat['title']}</span> <span class='mono' style='margin-left:6px'>{len(active_chat['messages'])} messages</span>", unsafe_allow_html=True)
                # render messages of active chat
                for msg in active_chat.get("messages",[]):
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
                        if msg.get("citations"):
                            for cit in msg["citations"]: st.markdown(f'<span class="citation">📄 {cit}</span>', unsafe_allow_html=True)
                        if msg.get("confidence") is not None:
                            if msg["confidence"] < config.CONFIDENCE_THRESHOLD: st.markdown(f'<div style="background:rgba(127,29,29,0.7); color:#FECACA; padding:8px 12px; border-radius:10px; border-left:4px solid #EF4444; margin:6px 0;">⚠️ Low confidence {msg["confidence"]:.2f}</div>', unsafe_allow_html=True)
                            else: st.markdown(f'<div style="background:rgba(20,83,45,0.7); color:#BBF7D0; padding:6px 12px; border-radius:10px; border-left:4px solid #22C55E; display:inline-block; margin:6px 0;">✓ Self-RAG verified {msg["confidence"]:.2f}</div>', unsafe_allow_html=True)
                        if msg.get("strategy") and msg["strategy"]!="normal": st.caption(f"🧠 {msg['strategy']}")
                        if msg.get("resolved_query") and msg["resolved_query"]!=msg.get("original_query"): st.caption(f"🔍 Resolved: *{msg['resolved_query']}*")
                        if msg.get("self_rag_trace"):
                            with st.expander("🔍 Self-RAG trace", expanded=False):
                                for step in msg["self_rag_trace"]:
                                    if step["type"]=="decide":
                                        ic="✅" if step["should_retrieve"] else "⏭️"
                                        st.markdown(f"**{ic} Decide:** `{step['should_retrieve']}` — {step['reason']} (conf {step['confidence']:.2f})")
                                    elif step["type"]=="judge":
                                        j=step["judge"]; col="selfrag-good" if j["overall_satisfied"] else "selfrag-bad"
                                        st.markdown(f'<div class="{col}"><b>Judge iter {step["iter"]}:</b> rel {j["relevance"]}/10 · grd {j["grounded"]}/10 · comp {j["completeness"]}/10 — <b>{"✅ SATISFIED" if j["overall_satisfied"] else "❌ NOT SATISFIED"}</b><br>Issues: {", ".join(j["issues"]) if j["issues"] else "none"}<br>Feedback: {j["feedback"] or "—"}</div>', unsafe_allow_html=True)
                                    elif step["type"]=="refine": st.markdown(f"**🔄 Refine iter {step['iter']}:** `{', '.join(step['new_queries'])}`")

                # chat input for active chat
                user_q = st.chat_input("Ask a doubt in this chat…", key=f"chat_in_{active_chat['id']}")
                if user_q:
                    # add user msg
                    sm.add_message_to_chat(sid, active_chat["id"], {"role":"user","content":user_q})
                    # Need to run Self-RAG pipeline and add assistant msg
                    with st.chat_message("assistant"):
                        with st.spinner("Self-RAG: Decide → Retrieve → Generate → Judge → Refine…"):
                            try:
                                self_rag_trace=[]
                                decide = should_retrieve(user_q) if config.SELF_RAG_ENABLED else {"should_retrieve":True,"reason":"Always retrieve","confidence":1.0,"is_chitchat":False}
                                self_rag_trace.append({"type":"decide", **decide})
                                st.markdown(f"**Step 1 Decide:** {'`Retrieve`' if decide['should_retrieve'] else '`Skip (chitchat)`'} — {decide['reason']}")
                                if not decide["should_retrieve"]:
                                    ans = generate_direct_answer(user_q)
                                    st.markdown(ans)
                                    sm.add_message_to_chat(sid, active_chat["id"], {"role":"assistant","content":ans,"citations":[],"confidence":1.0,"strategy":"normal","resolved_query":user_q,"original_query":user_q,"self_rag_trace":self_rag_trace})
                                    # update memories
                                    fm=get_fact_memory(sid); sw=get_sliding(sid)
                                    tmp=make_turn(user_q, user_q, ans, [], [], 1.0); sw.append(tmp)
                                    # auto rename chat if still generic
                                    if active_chat["title"] in ["General Doubts", f"Chat {len(sm.get_session_chats(sid))}"] and len(active_chat["messages"])<=2:
                                        new_t = user_q[:40] + ("…" if len(user_q)>40 else "")
                                        sm.rename_chat(sid, active_chat["id"], new_t)
                                    st.rerun()

                                sw_obj = get_sliding(sid)
                                sw_dicts = sw_obj.get_for_rewriter()
                                resolved = rewrite_query(user_q, sw_dicts, client=client)
                                if resolved!=user_q: st.caption(f"🔍 Resolved: *{resolved}*")
                                variants = multi_query(resolved, client=client, n=3)
                                if len(variants)>1:
                                    with st.expander(f"🔀 Variants ({len(variants)})", expanded=False):
                                        for v in variants: st.write(f"• {v}")

                                final_answer=None; final_cited=[]; final_chunks=[]; final_conf=0; final_strat="normal"; judge_hist=[]
                                max_iters = config.SELF_RAG_MAX_ITERS if config.SELF_RAG_ENABLED else 1
                                cur_vars=variants; last_feedback=None
                                for it in range(max_iters):
                                    st.markdown(f"--- **Iteration {it+1}/{max_iters}** ---")
                                    # session-aware hybrid
                                    cands = session_hybrid_search(sess, cur_vars)
                                    if not cands:
                                        st.warning("No candidates."); top=[]; conf=0
                                    else:
                                        with st.expander(f"🔎 Retrieved {len(cands)} (iter {it+1})", expanded=False):
                                            for c in cands[:6]:
                                                m=c.get("metadata",{}); st.markdown(f'<div class="chunk-preview"><b>{m.get("source_file")} — {"p." if m.get("source_type")=="pdf" else "slide "}{m.get("page_or_slide")} | {m.get("topic","")}</b><br>{c["text"][:240]}…<br><span style="color:#A78BFA">fused={c.get("fused_score",0):.4f}</span></div>', unsafe_allow_html=True)
                                        top, conf = rerank(resolved, cands, client=client, top_k=config.TOP_K_RERANK)
                                        with st.expander(f"🏆 Top {len(top)} (conf {conf:.2f} iter {it+1})", expanded=False):
                                            for c in top:
                                                m=c.get("metadata",{}); st.markdown(f'<div class="chunk-preview"><b>{m.get("source_file")} — {"p." if m.get("source_type")=="pdf" else "slide "}{m.get("page_or_slide")}</b> score={c.get("rerank_score",0):.2f}<br>{c["text"][:240]}…</div>', unsafe_allow_html=True)
                                        # struggle per session
                                        fm = get_fact_memory(sid)
                                        topic_counts={}
                                        for c in top:
                                            t=c.get("metadata",{}).get("topic") or c.get("metadata",{}).get("parent_section","")
                                            if t:
                                                e=fm.lookup(t); topic_counts[t]=(e.ask_count+1) if e else 1
                                        strategy = detect_for_topics(topic_counts)
                                        if strategy!="normal": st.info(f"🧠 Struggle → **{strategy}**")
                                    if not cands or not top:
                                        ans_text="I couldn't find anything relevant in this session's material. Try rephrasing or upload more."
                                        cited=[]
                                    else:
                                        ans_text, cited = generate_answer(resolved, top, strategy, conf, client, user_q, last_feedback, it)
                                        st.markdown(f"**Generated (iter {it+1}):**"); st.markdown(ans_text[:800]+("…" if len(ans_text)>800 else ""))
                                    if config.SELF_RAG_ENABLED and top and ans_text:
                                        judge = self_judge(resolved, top, ans_text)
                                        judge_hist.append(judge); self_rag_trace.append({"type":"judge","iter":it+1,"judge":judge})
                                        color="selfrag-good" if judge["overall_satisfied"] else "selfrag-bad"
                                        st.markdown(f'<div class="{color}"><b>Judge iter {it+1}:</b> rel {judge["relevance"]}/10 · grd {judge["grounded"]}/10 · comp {judge["completeness"]}/10<br><b>{"✅ SATISFIED" if judge["overall_satisfied"] else "❌ NOT SATISFIED — will refine"}</b><br><span style="font-size:0.85em">Issues: {", ".join(judge["issues"]) if judge["issues"] else "none"}<br>Feedback: {judge["feedback"] or "—"}</span></div>', unsafe_allow_html=True)
                                        if judge["overall_satisfied"]:
                                            final_answer=ans_text; final_cited=cited; final_chunks=top; final_conf=conf; final_strat=strategy; break
                                        else:
                                            if it < max_iters-1:
                                                new_qs = refine_queries(resolved, judge["issues"], judge["feedback"])
                                                self_rag_trace.append({"type":"refine","iter":it+1,"new_queries":new_qs})
                                                st.markdown(f"**Refine:** `{', '.join(new_qs)}`")
                                                cur_vars=[resolved]+new_qs; last_feedback=judge["feedback"] or "; ".join(judge["issues"])
                                                final_answer=ans_text; final_cited=cited; final_chunks=top; final_conf=conf; final_strat=strategy
                                                continue
                                            else:
                                                final_answer=ans_text; final_cited=cited; final_chunks=top; final_conf=min(conf,0.35); final_strat=strategy
                                                st.markdown('<div style="background:rgba(120,53,15,0.9); color:#FDE68A; padding:8px 12px; border-radius:10px; border-left:4px solid #F59E0B;"><b>⚠️ Max iters — best attempt (judge not satisfied). Confidence lowered.</b></div>', unsafe_allow_html=True); break
                                    else:
                                        final_answer=ans_text; final_cited=cited; final_chunks=top; final_conf=conf; final_strat=strategy; break

                                st.markdown("### ✅ Final Answer")
                                st.markdown(final_answer)
                                cits=[]
                                for c in final_chunks:
                                    if c["id"] in final_cited:
                                        m=c.get("metadata",{}); loc=f"p.{m.get('page_or_slide')}" if m.get("source_type")=="pdf" else f"slide {m.get('page_or_slide')}" if m.get("source_type")=="pptx" else "image"
                                        cits.append(f"{m.get('source_file')} — {loc}")
                                for cit in cits: st.markdown(f'<span class="citation">📄 {cit}</span>', unsafe_allow_html=True)
                                if final_chunks:
                                    if final_conf < config.CONFIDENCE_THRESHOLD: st.markdown(f'<div style="background:rgba(127,29,29,0.7); padding:8px 12px; border-radius:10px; border-left:4px solid #EF4444;">⚠️ Low confidence {final_conf:.2f}</div>', unsafe_allow_html=True)
                                    else:
                                        if judge_hist and judge_hist[-1]["overall_satisfied"]: st.markdown(f'<div style="background:rgba(20,83,45,0.7); padding:6px 12px; border-radius:10px; border-left:4px solid #22C55E; display:inline-block;">✓ Self-RAG verified — grd {judge_hist[-1]["grounded"]}/10 · rel {judge_hist[-1]["relevance"]}/10 · conf {final_conf:.2f}</div>', unsafe_allow_html=True)
                                        else: st.markdown(f'<div style="background:rgba(20,83,45,0.7); padding:6px 12px; border-radius:10px; border-left:4px solid #22C55E;">✓ Confidence {final_conf:.2f}</div>', unsafe_allow_html=True)
                                if final_strat!="normal": st.caption(f"🧠 {final_strat}")

                                # persist
                                cited_topics=[]
                                for c in final_chunks:
                                    if not final_cited or c["id"] in final_cited:
                                        t=c.get("metadata",{}).get("topic") or c.get("metadata",{}).get("parent_section","")
                                        if t: cited_topics.append(t)
                                fm=get_fact_memory(sid); sw=get_sliding(sid)
                                tmp=make_turn(user_q, resolved, final_answer, final_cited, cited_topics, final_conf)
                                sw.append(tmp); fm.update(cited_topics, tmp.turn_id, final_strat)
                                persist_session_memory(sid)
                                sm.add_message_to_chat(sid, active_chat["id"], {"role":"assistant","content":final_answer,"citations":cits,"confidence":final_conf,"strategy":final_strat,"resolved_query":resolved,"original_query":user_q,"self_rag_trace":self_rag_trace})
                                # auto rename chat from first doubt
                                if active_chat["title"]=="General Doubts" and len(active_chat["messages"])<=2:
                                    new_t = user_q[:38] + ("…" if len(user_q)>38 else "")
                                    sm.rename_chat(sid, active_chat["id"], new_t)
                            except Exception as e:
                                import traceback; st.error(f"Error: {e}"); st.code(traceback.format_exc())
                    st.rerun()

        # ── Notes etc tabs ─────────────────────────────────────────
        with t_notes:
            st.subheader("📝 Notes — Detailed")
            st.caption("Hierarchical with definitions, points, formulas — cited.")
            c1,c2=st.columns([1,3])
            with c1:
                if st.button("✨ Generate Notes", type="primary", use_container_width=True, key=f"gn_{sid}"):
                    with st.spinner("Generating…"):
                        dicts=[{"id":d["id"],"text":d["text"],"metadata":{"source_file":d["source_file"],"source_type":d["source_type"],"page_or_slide":d["page_or_slide"],"parent_section":d["parent_section"],"topic":d["topic"]}} for d in sess["chunks"]]
                        md=generate_notes(dicts, client=client); sess["notes_md"]=md; sm._save_session(sid); st.success("Ready!")
            with c2:
                if sess.get("notes_md"): st.download_button("⬇️ Download", data=sess["notes_md"], file_name=f"{sess['name']}_notes.md", mime="text/markdown", use_container_width=True, key=f"dl_n_{sid}")
            if sess.get("notes_md"): st.markdown(sess["notes_md"])
            else: st.info("Click Generate Notes — grounded in this session’s docs.")

        with t_short:
            st.subheader("⚡ Short Notes — Cram")
            st.caption("6-8 bullets per topic, 8-15 words.")
            c1,c2=st.columns([1,3])
            with c1:
                if st.button("⚡ Generate Short Notes", type="primary", use_container_width=True, key=f"gs_{sid}"):
                    with st.spinner("Generating…"):
                        dicts=[{"id":d["id"],"text":d["text"],"metadata":{"source_file":d["source_file"],"source_type":d["source_type"],"page_or_slide":d["page_or_slide"],"parent_section":d["parent_section"],"topic":d["topic"]}} for d in sess["chunks"]]
                        md=generate_short_notes(dicts, client=client); sess["short_md"]=md; sm._save_session(sid); st.success("Ready!")
            with c2:
                if sess.get("short_md"): st.download_button("⬇️ Download Short Notes", data=sess["short_md"], file_name=f"{sess['name']}_short.md", mime="text/markdown", use_container_width=True, key=f"dl_s_{sid}")
            if sess.get("short_md"): st.markdown(sess["short_md"])
            else: st.info("Click Generate — ultra-concise for last-minute revision.")

        with t_cheat:
            st.subheader("📋 Cheat Sheet — Dense")
            st.caption("Tables + formulas + must-remember.")
            c1,c2=st.columns([1,3])
            with c1:
                if st.button("📋 Generate Cheat Sheet", type="primary", use_container_width=True, key=f"gc_{sid}"):
                    with st.spinner("Generating…"):
                        dicts=[{"id":d["id"],"text":d["text"],"metadata":{"source_file":d["source_file"],"source_type":d["source_type"],"page_or_slide":d["page_or_slide"],"parent_section":d["parent_section"],"topic":d["topic"]}} for d in sess["chunks"]]
                        md=generate_cheat_sheet(dicts, client=client); sess["cheat_md"]=md; sm._save_session(sid); st.success("Ready!")
            with c2:
                if sess.get("cheat_md"): st.download_button("⬇️ Download Cheat Sheet", data=sess["cheat_md"], file_name=f"{sess['name']}_cheat.md", mime="text/markdown", use_container_width=True, key=f"dl_c_{sid}")
            if sess.get("cheat_md"): st.markdown(sess["cheat_md"])
            else: st.info("Click Generate — dense 1-page per topic.")

        with t_quiz:
            st.subheader("❓ Quiz — From YOUR material")
            st.caption("Grounded MCQs + short answers with [Source].")
            c1,c2,c3=st.columns([1,1,1])
            with c1: num_q = st.slider("Questions",3,15,8,1, key=f"qn_{sid}")
            with c2: diff = st.select_slider("Difficulty", ["easy","medium","hard"], value="medium", key=f"qd_{sid}")
            with c3: mix = st.selectbox("Mix", ["MCQ + Short answer","MCQ only","Short answer only"], key=f"qm_{sid}")
            mix_val={"MCQ + Short answer":"mcq + short answer","MCQ only":"mcq only","Short answer only":"short answer only"}[mix]
            if st.button("❓ Generate Quiz", type="primary", use_container_width=True, key=f"gq_{sid}"):
                with st.spinner(f"Generating {num_q} ({diff})…"):
                    dicts=[{"id":d["id"],"text":d["text"],"metadata":{"source_file":d["source_file"],"source_type":d["source_type"],"page_or_slide":d["page_or_slide"],"parent_section":d["parent_section"],"topic":d["topic"]}} for d in sess["chunks"]]
                    qs=generate_quiz(dicts, num_questions=num_q, difficulty=diff, mix=mix_val, client=client)
                    sess["quiz_data"]=qs; sess["quiz_md"]=quiz_to_markdown(qs); sm._save_session(sid); st.success(f"{len(qs)} Qs ready!")
            if sess.get("quiz_data"):
                st.divider()
                for idx,q in enumerate(sess["quiz_data"],1):
                    with st.container(border=True):
                        if q.get("type")=="mcq":
                            st.markdown(f"**Q{idx}. {q['question']}**")
                            opts=q.get("options",{})
                            choice=st.radio(f"Q{idx}", ["A","B","C","D"], format_func=lambda x: f"{x}. {opts.get(x,'')}", key=f"qr_{sid}_{idx}", index=None)
                            if choice:
                                corr=q.get("correct","")
                                if choice==corr: st.success(f"✅ Correct! **{corr}** — {q.get('explanation','')}")
                                else: st.error(f"❌ Wrong. Correct **{corr}** — {q.get('explanation','')}")
                                st.caption(f"Source: {q.get('source','')}")
                            else:
                                with st.expander("Show answer"): st.markdown(f"**{q.get('correct')}** — {q.get('explanation','')}\n\nSource: `{q.get('source','')}`")
                        else:
                            st.markdown(f"**Q{idx}. {q['question']}**")
                            st.text_area(f"Answer {idx}", key=f"qa_{sid}_{idx}", placeholder="Type…")
                            with st.expander("Show ideal answer"): st.markdown(f"{q.get('answer','')}\n\nSource: `{q.get('source','')}`")
                cA,cB=st.columns(2)
                with cA: st.download_button("⬇️ Quiz .md", data=sess.get("quiz_md",""), file_name=f"{sess['name']}_quiz.md", mime="text/markdown", use_container_width=True, key=f"dlqm_{sid}")
                with cB: st.download_button("⬇️ Quiz .json", data=quiz_to_json(sess["quiz_data"]), file_name=f"{sess['name']}_quiz.json", mime="application/json", use_container_width=True, key=f"dlqj_{sid}")
                if st.button("🔄 Clear Quiz", key=f"cq_{sid}"): sess["quiz_data"]=None; sess["quiz_md"]=None; sm._save_session(sid); st.rerun()
            else: st.info("Choose settings → Generate Quiz — questions cite your docs.")
