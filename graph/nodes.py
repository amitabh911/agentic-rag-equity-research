"""
graph/nodes.py

Each function here is a "node" in the graph. A node takes the current
AgentState, does its job, and returns a dict of fields to update. LangGraph
handles merging that back into the shared state.

Flow: route -> retrieve -> grade -> (rewrite -> retrieve -> grade)* -> synthesize
"""

import os
import sys
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Allow importing our ingestion/tools modules from sibling folders
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from ingestion.doc_index import query_docs
from tools.web_search import query_web
from tools.sql_tool import query_sql

load_dotenv()

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        api_key = os.getenv("GROQ_API_KEY")
        _llm = ChatGroq(model="openai/gpt-oss-120b", api_key=api_key, temperature=0)
    return _llm


# ---------------------------------------------------------------------------
# 1. ROUTER - decides which source(s) this question needs
# ---------------------------------------------------------------------------
def route_node(state: dict) -> dict:
    llm = _get_llm()
    prompt = f"""Classify which data source(s) are needed to answer this question.
Options: "docs" (company annual reports/strategy/risk factors - static info),
"web" (live/recent news), "sql" (numeric financial data - revenue, profit, EPS,
comparisons across companies/quarters).

A question can need more than one source. Reply with ONLY a comma-separated
list from: docs, web, sql. No explanation.

Question: "{state['question']}"
"""
    response = llm.invoke(prompt)
    sources = [s.strip().lower() for s in response.content.split(",")]
    sources = [s for s in sources if s in ("docs", "web", "sql")]
    if not sources:
        sources = ["docs"]  # safe fallback
    print(f"[router] question -> sources: {sources}")
    return {"route": sources}


# ---------------------------------------------------------------------------
# 2. RETRIEVE - calls each selected source's tool
# ---------------------------------------------------------------------------
def retrieve_node(state: dict) -> dict:
    retrieved = {}
    for source in state["route"]:
        if source == "docs":
            retrieved["docs"] = query_docs(state["question"])
        elif source == "web":
            retrieved["web"] = query_web(state["question"])
        elif source == "sql":
            result = query_sql(state["question"])
            # Wrap SQL result in the same {"text","score","source"} shape as others
            if result["rows"]:
                text = f"SQL: {result['sql']}\nResults: {result['rows']}"
                retrieved["sql"] = [{"text": text, "score": 1.0, "source": "financials.db"}]
            else:
                retrieved["sql"] = []
    print(f"[retrieve] got results from: {list(retrieved.keys())}")
    return {"retrieved": retrieved}


# ---------------------------------------------------------------------------
# 3. GRADE - LLM judges whether retrieved content actually answers the question
# ---------------------------------------------------------------------------
def grade_node(state: dict) -> dict:
    llm = _get_llm()
    all_text = ""
    for source, results in state["retrieved"].items():
        for r in results:
            all_text += f"\n[{source}] {r['text'][:500]}"

    if not all_text.strip():
        print("[grade] no content retrieved -> score 0.0")
        return {"relevance_score": 0.0}

    prompt = f"""Question: "{state['question']}"

Retrieved content:
{all_text[:3000]}

On a scale of 0.0 to 1.0, how well does this retrieved content answer the
question? Reply with ONLY a number, e.g. "0.8". No explanation.
"""
    response = llm.invoke(prompt)
    try:
        score = float(response.content.strip())
    except ValueError:
        score = 0.5  # fallback if the model doesn't return a clean number
    print(f"[grade] relevance score: {score}")
    return {"relevance_score": score}


# ---------------------------------------------------------------------------
# 4. REWRITE - reformulates the question if relevance was weak
# ---------------------------------------------------------------------------
def rewrite_node(state: dict) -> dict:
    llm = _get_llm()
    prompt = f"""This question didn't retrieve good results:
"{state['question']}"

Rewrite it to be clearer or more specific, keeping the same intent. Reply
with ONLY the rewritten question, no explanation.
"""
    response = llm.invoke(prompt)
    new_question = response.content.strip()
    print(f"[rewrite] '{state['question']}' -> '{new_question}'")
    return {
        "question": new_question,
        "retry_count": state["retry_count"] + 1,
    }


# ---------------------------------------------------------------------------
# 5. SYNTHESIZE - generates the final answer from whatever was retrieved
# ---------------------------------------------------------------------------
def synthesize_node(state: dict) -> dict:
    llm = _get_llm()
    all_text = ""
    for source, results in state["retrieved"].items():
        for r in results:
            src_label = r.get("source", source)
            all_text += f"\n[{source} - {src_label}] {r['text'][:500]}"

    if not all_text.strip():
        return {"answer": "I couldn't find enough grounded information to answer this confidently."}

    prompt = f"""Answer this question using ONLY the retrieved content below.
Cite which source each piece of information came from. If the content doesn't
fully answer the question, say so honestly rather than guessing.

Question: {state['original_question']}

Retrieved content:
{all_text[:3000]}

Answer:
"""
    response = llm.invoke(prompt)
    return {"answer": response.content.strip()}


# ---------------------------------------------------------------------------
# Conditional edge logic - decides whether to retry or move to synthesis
# ---------------------------------------------------------------------------
def should_retry(state: dict) -> str:
    if state["relevance_score"] >= 0.6:
        return "synthesize"
    if state["retry_count"] >= 2:
        print("[decision] max retries hit, synthesizing with what we have")
        return "synthesize"
    return "rewrite"
