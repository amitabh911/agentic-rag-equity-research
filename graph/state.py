"""
graph/state.py

Defines the shared state that flows through every node in the graph.
Every node reads from this and returns a dict of updates - LangGraph merges
those updates back into the state automatically.
"""

from typing import TypedDict, List, Dict, Optional


class AgentState(TypedDict):
    question: str                  # current question (may get rewritten)
    original_question: str         # the user's original question, kept for the final answer
    route: List[str]               # which sources to use: subset of ["docs", "web", "sql"]
    retrieved: Dict[str, List[dict]]  # results per source, e.g. {"docs": [...], "web": [...]}
    relevance_score: float         # 0-1, how relevant the grader judged the retrieved content
    retry_count: int               # how many rewrite-and-retry loops we've done
    answer: Optional[str]          # final synthesized answer
