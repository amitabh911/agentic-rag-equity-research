# Dynamic Agentic RAG — Equity Research Assistant

A Retrieval-Augmented Generation system that goes beyond static RAG: an LLM-driven agent dynamically routes each question across multiple data sources, grades whether what it retrieved is actually good enough to answer with, and self-corrects (rewrite + retry) before responding — rather than always following the same fixed retrieve-then-generate pipeline.

Built as a company research assistant covering TCS, Infosys, Reliance, HDFC Bank, and Tata Motors.

## Why this exists

Standard RAG always does the same thing: embed the query, pull top-k chunks from one vector store, generate an answer. It has no way to know if the retrieved context was actually relevant, and no way to look anywhere else if it wasn't.

This project adds the missing layer: a **LangGraph** state machine that decides *where* to look, *checks* whether what it found is good enough, and *retries* with a reformulated question when it isn't — closing the loop between retrieval and generation instead of trusting retrieval blindly.

## Architecture

```
question → [router] → [retrieve] → [grade] --(relevant)--> [synthesize] → answer
                            ^                  |
                            |         (weak, retries < 2)
                            |                  v
                            +------------ [rewrite]
```

**Sources** (the router picks one or more per question):
- **Docs** — company annual report excerpts, indexed with LlamaIndex, embedded locally (`bge-small-en-v1.5`), stored in ChromaDB
- **Web** — live news search via Tavily
- **SQL** — quarterly financials (revenue, net profit, EPS) in SQLite; the LLM writes the SQL query itself from the natural-language question

**Orchestration**: LangGraph, using Groq (`openai/gpt-oss-120b`) as the reasoning core for routing, grading, query rewriting, SQL generation, and final synthesis.

**Reliability**: if retrieved content scores below 0.6 relevance (graded by the LLM itself), the question is rewritten and retried, up to 2 times, before the agent gives its best answer — including honestly saying so if it still couldn't find grounded information, rather than guessing.

## Evaluation

Scored with [Ragas](https://github.com/explodinggradients/ragas) across 4 test questions spanning all source types (docs-only, SQL-only, web-only, and multi-source):

| Metric | Average |
|---|---|
| Faithfulness (no hallucination) | 0.964 |
| Answer Relevancy | 0.906 |

Full per-question results in `eval/results.csv`.

## Project structure

```
├── app.py                 # Streamlit UI
├── ingestion/
│   └── doc_index.py        # LlamaIndex + ChromaDB document retrieval
├── tools/
│   ├── web_search.py       # Tavily web search
│   └── sql_tool.py         # LLM-generated SQL over SQLite
├── graph/
│   ├── state.py             # LangGraph state schema
│   ├── nodes.py              # router, retrieve, grade, rewrite, synthesize
│   └── build_graph.py        # graph assembly + entry points
├── eval/
│   └── run_eval.py          # Ragas evaluation harness
├── data/
│   ├── docs/                 # source documents
│   ├── create_db.py          # builds financials.db
│   └── financials.db         # quarterly financials (sample data)
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your free API keys:
- [Groq](https://console.groq.com) — LLM inference
- [Tavily](https://tavily.com) — web search

Build the data layer:
```bash
python ingestion/doc_index.py    # embeds docs into ChromaDB
python data/create_db.py         # creates financials.db
```

Run the agent directly:
```bash
python graph/build_graph.py
```

Or launch the UI:
```bash
streamlit run app.py
```

Run the evaluation suite:
```bash
python eval/run_eval.py
```

## Tech stack

LangGraph · LangChain · LlamaIndex · ChromaDB · Groq (Llama/GPT-OSS) · Tavily · SQLite · Ragas · Streamlit · HuggingFace embeddings (local, free)

## Notes on design decisions

- **Free-tier only**: every component (LLM inference, embeddings, web search) runs on free tiers — no paid API dependency, deliberately, to keep this reproducible.
- **SELECT-only SQL safety**: the SQL tool refuses to execute anything that isn't a `SELECT` statement, regardless of what the LLM generates.
- **Reference-free evaluation**: Ragas faithfulness/answer-relevancy don't require hand-labeled ground truth, so the eval suite scales to new questions without manual annotation.
