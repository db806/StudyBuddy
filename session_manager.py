"""
session_manager.py — Named sessions + per-session chats (folders) + per-session index

Each session = folder containing:
  - chunks, embeddings, bm25_index
  - file list, created_at, name
  - chats: dict[chat_id -> {title, messages[], created_at, updated_at, fact_memory, sliding_window}]
  - notes artifacts: notes_md, short_md, cheat_md, quiz_data
Persists to data/sessions/<session_id>.json (lightweight). Embeddings kept in memory + per-session chroma collection.
"""
import os, json, time, uuid
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional
import streamlit as st

SESSIONS_DIR = "data/sessions"

def _ensure_dir():
    os.makedirs(SESSIONS_DIR, exist_ok=True)

def _sid(): return uuid.uuid4().hex[:8]

def _now_ts(): return time.time()
def _now_str(): return time.strftime("%Y-%m-%d %H:%M")

# ── In-memory store lives in st.session_state.sessions ──────────────
# structure: { session_id: SessionDict }

def _init_store():
    if "sessions" not in st.session_state:
        st.session_state.sessions = {}  # type: Dict[str, Dict]
        # try load from disk index
        _load_all_from_disk()
    if "current_session_id" not in st.session_state:
        st.session_state.current_session_id = None
    if "current_chat_id" not in st.session_state:
        st.session_state.current_chat_id = None

def _load_all_from_disk():
    _ensure_dir()
    idx_path = os.path.join(SESSIONS_DIR, "_index.json")
    if os.path.exists(idx_path):
        try:
            with open(idx_path,"r",encoding="utf-8") as f:
                idx = json.load(f)
            for sid, meta in idx.items():
                # load full session file if exists
                sess_path = os.path.join(SESSIONS_DIR, f"{sid}.json")
                if os.path.exists(sess_path):
                    with open(sess_path,"r",encoding="utf-8") as sf:
                        data = json.load(sf)
                    # restore but keep in-memory only light fields; chunks/embeddings are not persisted fully to keep file small — we keep them in memory if available else empty
                    st.session_state.sessions[sid] = data
                else:
                    # create stub
                    st.session_state.sessions[sid] = {
                        "id": sid,
                        "name": meta.get("name", "Untitled"),
                        "created_at": meta.get("created_at",""),
                        "created_ts": meta.get("created_ts", _now_ts()),
                        "updated_ts": meta.get("updated_ts", _now_ts()),
                        "ingested_files": meta.get("ingested_files", []),
                        "chunks": [],
                        "embeddings": [],
                        "bm25_built": False,
                        "chats": {},
                        "active_chat_id": None,
                        "notes_md": None,
                        "short_md": None,
                        "cheat_md": None,
                        "quiz_data": None,
                    }
        except Exception as e:
            print(f"[session_manager] load failed: {e}")

def _save_index():
    _ensure_dir()
    idx = {}
    for sid, s in st.session_state.sessions.items():
        idx[sid] = {
            "name": s.get("name","Untitled"),
            "created_at": s.get("created_at",""),
            "created_ts": s.get("created_ts",0),
            "updated_ts": s.get("updated_ts", _now_ts()),
            "ingested_files": s.get("ingested_files",[]),
            "num_chunks": len(s.get("chunks",[])),
            "num_chats": len(s.get("chats",{})),
        }
    with open(os.path.join(SESSIONS_DIR, "_index.json"),"w",encoding="utf-8") as f:
        json.dump(idx, f, indent=2)

def _save_session(sid: str):
    _ensure_dir()
    s = st.session_state.sessions.get(sid)
    if not s: return
    # persist light version (exclude embeddings for size — store but truncated)
    to_save = dict(s)
    # embeddings can be large, store as list; keep but ensure json serializable
    # For now we persist everything except raw chunk dataclass objects are already dicts
    # Convert chunk objects to dicts if needed
    path = os.path.join(SESSIONS_DIR, f"{sid}.json")
    try:
        # ensure chunks are serializable dicts
        serializable = json.loads(json.dumps(to_save, default=str))
        with open(path,"w",encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)
    except Exception as e:
        print(f"[session_manager] save {sid} failed: {e}")
    _save_index()

# ── Public API ───────────────────────────────────────────────────────

def create_session(name: str) -> str:
    _init_store()
    name = name.strip() or f"Session {len(st.session_state.sessions)+1}"
    sid = _sid()
    sess = {
        "id": sid,
        "name": name,
        "created_at": _now_str(),
        "created_ts": _now_ts(),
        "updated_ts": _now_ts(),
        "ingested_files": [],
        "chunks": [],  # list of dicts {id, source_file, source_type, page_or_slide, parent_section, topic, text}
        "embeddings": [],  # aligned with chunks
        "bm25_data": None,  # will hold BM25Index pickled? we store tokenized? simpler rebuild on load
        "chats": {},  # chat_id -> {id, title, messages[], created_at, updated_ts}
        "active_chat_id": None,
        "notes_md": None,
        "short_md": None,
        "cheat_md": None,
        "quiz_data": None,
        "quiz_md": None,
    }
    # create default chat
    chat_id = _sid()
    sess["chats"][chat_id] = {
        "id": chat_id,
        "title": "General Doubts",
        "messages": [],  # {role, content, citations, confidence, strategy, resolved_query, self_rag_trace, ts}
        "created_at": _now_str(),
        "updated_ts": _now_ts(),
    }
    sess["active_chat_id"] = chat_id
    st.session_state.sessions[sid] = sess
    st.session_state.current_session_id = sid
    st.session_state.current_chat_id = chat_id
    _save_session(sid)
    return sid

def get_sessions() -> Dict[str, Dict]:
    _init_store()
    return st.session_state.sessions

def get_session(sid: str) -> Optional[Dict]:
    _init_store()
    return st.session_state.sessions.get(sid)

def get_current_session() -> Optional[Dict]:
    _init_store()
    sid = st.session_state.get("current_session_id")
    if not sid: return None
    return st.session_state.sessions.get(sid)

def set_current_session(sid: str):
    _init_store()
    if sid in st.session_state.sessions:
        st.session_state.current_session_id = sid
        # set active chat to first
        sess = st.session_state.sessions[sid]
        if sess.get("active_chat_id") and sess["active_chat_id"] in sess["chats"]:
            st.session_state.current_chat_id = sess["active_chat_id"]
        elif sess["chats"]:
            first = next(iter(sess["chats"]))
            st.session_state.current_chat_id = first
            sess["active_chat_id"] = first
        else:
            st.session_state.current_chat_id = None

def rename_session(sid: str, new_name: str):
    _init_store()
    s = st.session_state.sessions.get(sid)
    if not s: return
    s["name"] = new_name.strip() or s["name"]
    s["updated_ts"] = _now_ts()
    _save_session(sid)

def delete_session(sid: str):
    _init_store()
    if sid in st.session_state.sessions:
        del st.session_state.sessions[sid]
        if st.session_state.get("current_session_id")==sid:
            st.session_state.current_session_id=None
            st.session_state.current_chat_id=None
        # delete file
        try:
            os.remove(os.path.join(SESSIONS_DIR, f"{sid}.json"))
        except: pass
        _save_index()

def add_chunks_to_session(sid: str, chunk_dicts: List[Dict], embeddings: List[List[float]], ingested_files: List[str]):
    _init_store()
    s = st.session_state.sessions.get(sid)
    if not s: return
    # chunk_dicts: list of {id, text, source_file, source_type, page_or_slide, parent_section, topic}
    s["chunks"].extend(chunk_dicts)
    s["embeddings"].extend(embeddings)
    for f in ingested_files:
        if f not in s["ingested_files"]:
            s["ingested_files"].append(f)
    s["updated_ts"] = _now_ts()
    # build bm25 tokenized data for quick rebuild (store texts)
    # we lazily rebuild BM25Index on demand from chunks
    _save_session(sid)

def get_session_bm25(sid: str):
    """Build fresh BM25Index from session chunks (in-memory)."""
    from indexing.bm25_index import BM25Index
    sess = get_session(sid)
    if not sess or not sess.get("chunks"):
        return None
    # convert dict chunks to mock objects with .id .text etc for build()
    class _C:
        def __init__(self, d): self.__dict__.update(d)
        @property
        def id(self): return self.__dict__["id"]
        @property
        def text(self): return self.__dict__["text"]
        @property
        def source_file(self): return self.__dict__["source_file"]
        @property
        def source_type(self): return self.__dict__["source_type"]
        @property
        def page_or_slide(self): return self.__dict__["page_or_slide"]
        @property
        def parent_section(self): return self.__dict__.get("parent_section","")
        @property
        def topic(self): return self.__dict__.get("topic","")
    objs = [_C(d) for d in sess["chunks"]]
    bm = BM25Index()
    bm.build(objs)
    return bm

def get_session_chats(sid: str) -> Dict[str, Dict]:
    s = get_session(sid)
    if not s: return {}
    return s.get("chats",{})

def create_chat(sid: str, title: str) -> str:
    _init_store()
    s = st.session_state.sessions.get(sid)
    if not s: return None
    cid = _sid()
    s["chats"][cid] = {
        "id": cid,
        "title": title.strip() or f"Chat {len(s['chats'])+1}",
        "messages": [],
        "created_at": _now_str(),
        "updated_ts": _now_ts(),
    }
    s["active_chat_id"] = cid
    st.session_state.current_chat_id = cid
    s["updated_ts"] = _now_ts()
    _save_session(sid)
    return cid

def rename_chat(sid: str, cid: str, new_title: str):
    s = get_session(sid)
    if not s or cid not in s["chats"]: return
    s["chats"][cid]["title"] = new_title.strip() or s["chats"][cid]["title"]
    s["chats"][cid]["updated_ts"] = _now_ts()
    s["updated_ts"] = _now_ts()
    _save_session(sid)

def delete_chat(sid: str, cid: str):
    s = get_session(sid)
    if not s or cid not in s["chats"]: return
    del s["chats"][cid]
    if s.get("active_chat_id")==cid:
        s["active_chat_id"] = next(iter(s["chats"]), None)
        st.session_state.current_chat_id = s["active_chat_id"]
    if s["active_chat_id"] is None and s["chats"]:
        s["active_chat_id"] = next(iter(s["chats"]))
    _save_session(sid)

def set_active_chat(sid: str, cid: str):
    s = get_session(sid)
    if not s or cid not in s["chats"]: return
    s["active_chat_id"] = cid
    st.session_state.current_chat_id = cid
    _save_session(sid)

def add_message_to_chat(sid: str, cid: str, msg: Dict):
    s = get_session(sid)
    if not s or cid not in s["chats"]: return
    msg = dict(msg)
    msg["ts"] = _now_str()
    s["chats"][cid]["messages"].append(msg)
    s["chats"][cid]["updated_ts"] = _now_ts()
    s["updated_ts"] = _now_ts()
    _save_session(sid)

def get_active_chat(sid: str) -> Optional[Dict]:
    s = get_session(sid)
    if not s: return None
    cid = s.get("active_chat_id") or st.session_state.get("current_chat_id")
    if not cid: return None
    return s["chats"].get(cid)

def get_active_chat_id(sid: str) -> Optional[str]:
    s = get_session(sid)
    if not s: return None
    return s.get("active_chat_id")
