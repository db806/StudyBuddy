"""
memory/struggle_detector.py — Detect repeated confusion, return strategy flag (Spec 5.8)
"""
from typing import Literal
import config

Strategy = Literal["normal", "simplified", "worked_example"]

def struggle_detector(ask_count: int) -> Strategy:
    """
    Spec:
      ask_count >= 3 → worked_example
      ask_count >= 2 → simplified (via simplify)
      else → normal
    Note: ask_count is AFTER increment for current turn, so 2 means 2nd ask.
    """
    if ask_count >= config.STRUGGLE_THRESHOLD_WORKED:
        return "worked_example"
    if ask_count >= config.STRUGGLE_THRESHOLD_SIMPLIFY:
        return "simplified"
    return "normal"


def detect_for_topics(topic_counts: dict) -> Strategy:
    """
    Given {topic: ask_count_after_increment}, return the most severe strategy
    across all topics in the current answer (if any topic shows struggle, adapt).
    """
    if not topic_counts:
        return "normal"
    max_count = max(topic_counts.values())
    return struggle_detector(max_count)
