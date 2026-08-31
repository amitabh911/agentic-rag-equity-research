"""
tools/web_search.py

Wraps the Tavily API for live web search. Used when the router decides a
question needs current/recent information that static documents won't have
(e.g. "any recent news on X").

Returns results in the same shape as ingestion/doc_index.py's query_docs()
- {"text", "score", "source"} - so the grading node can treat docs and web
results uniformly without caring which source they came from.
"""

import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise ValueError(
                "TAVILY_API_KEY not found. Make sure you have a .env file "
                "(copy .env.example to .env) with your key filled in."
            )
        _client = TavilyClient(api_key=api_key)
    return _client


def query_web(question: str, max_results: int = 3):
    """Search the web for a question. Returns list of
    {"text", "score", "source"} dicts, same shape as doc retrieval results."""
    client = _get_client()
    response = client.search(query=question, max_results=max_results)

    results = []
    for r in response.get("results", []):
        results.append({
            "text": r.get("content", ""),
            "score": r.get("score", 0.0),
            "source": r.get("url", "unknown"),
        })
    return results


if __name__ == "__main__":
    # Quick manual test
    results = query_web("latest news on Infosys")
    for r in results:
        print(f"\n[score={r['score']:.3f}] source={r['source']}")
        print(r["text"][:200], "...")
