"""
memory/sliding_window.py — Last N raw turns for pronoun/follow-up resolution (Spec 5.8)
"""
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any
import time
import uuid
import config


@dataclass
class SessionTurn:
    turn_id: str
    timestamp: float
    user_query: str
    resolved_query: str
    answer: str
    cited_chunk_ids: List[str]
    topic_tags: List[str]
    confidence_score: float

    def to_dict(self):
        return asdict(self)


class SlidingWindow:
    def __init__(self, maxlen: int = None):
        self.maxlen = maxlen or config.SLIDING_WINDOW_SIZE
        self._deque: deque[SessionTurn] = deque(maxlen=self.maxlen)

    def append(self, turn: SessionTurn):
        self._deque.append(turn)

    def get_turns(self) -> List[SessionTurn]:
        return list(self._deque)

    def get_turns_as_dicts(self) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in self._deque]

    def get_for_rewriter(self) -> List[Dict[str, Any]]:
        """Minimal shape for query_rewriter: [{user_query, resolved_query, answer}]"""
        return [
            {"user_query": t.user_query, "resolved_query": t.resolved_query, "answer": t.answer}
            for t in self._deque
        ]

    def __len__(self):
        return len(self._deque)

    def clear(self):
        self._deque.clear()


def make_turn(
    user_query: str,
    resolved_query: str,
    answer: str,
    cited_chunk_ids: List[str],
    topic_tags: List[str],
    confidence_score: float,
) -> SessionTurn:
    return SessionTurn(
        turn_id=str(uuid.uuid4())[:8],
        timestamp=time.time(),
        user_query=user_query,
        resolved_query=resolved_query,
        answer=answer,
        cited_chunk_ids=cited_chunk_ids,
        topic_tags=topic_tags,
        confidence_score=confidence_score,
    )
