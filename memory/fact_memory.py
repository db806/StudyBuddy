"""
memory/fact_memory.py — Structured persistence: topic → ask-count (Spec 5.8)
"""
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
import time


@dataclass
class FactMemoryEntry:
    topic: str
    ask_count: int = 0
    first_asked_turn: str = ""
    last_asked_turn: str = ""
    last_strategy_used: str = "normal"  # normal | simplified | worked_example

    def to_dict(self):
        return asdict(self)


class FactMemory:
    """
    dict[topic_normalized] -> FactMemoryEntry
    Topic keys are lowercased, stripped.
    """
    def __init__(self):
        self._store: Dict[str, FactMemoryEntry] = {}

    @staticmethod
    def _norm(topic: str) -> str:
        return topic.strip().lower()

    def update(self, topics: List[str], turn_id: str, strategy: str = "normal"):
        for raw_topic in topics:
            if not raw_topic or not raw_topic.strip():
                continue
            key = self._norm(raw_topic)
            if key not in self._store:
                self._store[key] = FactMemoryEntry(
                    topic=raw_topic.strip(),  # preserve original casing for display
                    ask_count=1,
                    first_asked_turn=turn_id,
                    last_asked_turn=turn_id,
                    last_strategy_used=strategy,
                )
            else:
                entry = self._store[key]
                entry.ask_count += 1
                entry.last_asked_turn = turn_id
                entry.last_strategy_used = strategy
                # keep original topic label (first seen) for display consistency

    def lookup(self, topic: str) -> Optional[FactMemoryEntry]:
        return self._store.get(self._norm(topic))

    def get_all(self) -> Dict[str, FactMemoryEntry]:
        return dict(self._store)

    def get_struggled(self, threshold: int = 2) -> List[FactMemoryEntry]:
        """Topics asked >= threshold times, sorted by ask_count desc."""
        filtered = [e for e in self._store.values() if e.ask_count >= threshold]
        filtered.sort(key=lambda x: x.ask_count, reverse=True)
        return filtered

    def to_dict(self) -> Dict[str, Dict]:
        return {k: v.to_dict() for k, v in self._store.items()}

    def load_dict(self, data: Dict[str, Dict]):
        for k, v in data.items():
            self._store[k] = FactMemoryEntry(**v)

    def clear(self):
        self._store.clear()

    def __len__(self):
        return len(self._store)
