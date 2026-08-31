"""
graph/build_graph.py

Wires the nodes into a graph:

  START -> route -> retrieve -> grade --(good enough)--> synthesize -> END
                        ^                  |
                        |            (weak, retries left)
                        |                  v
                        +------------- rewrite

Run directly to test with a sample question end-to-end.
"""

import sys
import os
from langgraph.graph import StateGraph, END

sys.path.append(os.path.dirname(__file__))
from state import AgentState
from nodes import (
    route_node,
    retrieve_node,
    grade_node,
    rewrite_node,
    synthesize_node,
    should_retry,
)


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("route", route_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("route")
    graph.add_edge("route", "retrieve")
    graph.add_edge("retrieve", "grade")

    # Conditional: after grading, either move to synthesize or loop back via rewrite
    graph.add_conditional_edges(
        "grade",
        should_retry,
        {"synthesize": "synthesize", "rewrite": "rewrite"},
    )
    graph.add_edge("rewrite", "retrieve")  # after rewriting, try retrieval again
    graph.add_edge("synthesize", END)

    return graph.compile()


def ask(question: str):
    app = build_graph()
    initial_state = {
        "question": question,
        "original_question": question,
        "route": [],
        "retrieved": {},
        "relevance_score": 0.0,
        "retry_count": 0,
        "answer": None,
    }
    final_state = app.invoke(initial_state)
    return final_state["answer"]


def ask_with_state(question: str):
    """Like ask(), but returns the full final state - used by eval/run_eval.py
    to get both the answer AND the retrieved context it was graded against."""
    app = build_graph()
    initial_state = {
        "question": question,
        "original_question": question,
        "route": [],
        "retrieved": {},
        "relevance_score": 0.0,
        "retry_count": 0,
        "answer": None,
    }
    return app.invoke(initial_state)


if __name__ == "__main__":
    question = "What are TCS's key risk factors, and how does that compare to their latest quarterly net profit trend?"
    print(f"\nQuestion: {question}\n")
    answer = ask(question)
    print(f"\n=== ANSWER ===\n{answer}")
