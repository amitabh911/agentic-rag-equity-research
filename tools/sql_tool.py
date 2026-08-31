"""
tools/sql_tool.py

Converts a natural-language question into a SQL query (using Groq/Llama 3.3)
and runs it against data/financials.db. This is the "structured data" arm of
our agent - used for questions like "which company had the highest revenue
growth last quarter" that docs/web can't answer well.

Safety: we only allow SELECT statements. If the LLM's output isn't a SELECT,
we refuse to execute it rather than risk a destructive query.
"""

import os
import re
import sqlite3
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "financials.db")

SCHEMA = """
Table: quarterly_financials
Columns:
  company        TEXT   (values: 'TCS', 'Infosys', 'Reliance', 'HDFC Bank', 'Tata Motors')
  quarter        TEXT   (values: 'Q1FY25', 'Q2FY25')
  revenue_cr     REAL   (revenue in INR crore)
  net_profit_cr  REAL   (net profit in INR crore)
  eps            REAL   (earnings per share, INR)
"""

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Make sure your .env file has it set."
            )
        _llm = ChatGroq(model="openai/gpt-oss-120b", api_key=api_key, temperature=0)
    return _llm


def _generate_sql(question: str) -> str:
    """Asks the LLM to write a SQL SELECT query for the given question."""
    llm = _get_llm()
    prompt = f"""You are a SQL expert. Given this table schema:

{SCHEMA}

Write a single SQLite SELECT query that retrieves the data-relevant part of
this question:
"{question}"

Rules:
- The question may include things this table can't answer (e.g. risk factors,
  strategy, news) - IGNORE those parts and focus only on what this table CAN
  answer (company names, quarters, revenue, profit, EPS).
- If the question mentions a specific company, filter to that company using
  the exact values shown in the schema (e.g. 'TCS', not 'Tata Consultancy Services').
- NEVER refuse or explain - always output your best-effort SELECT query for
  the closest relevant data, even if the question is only partially about
  financials.
- Output ONLY the raw SQL query, no explanation, no markdown code fences.
- Only use SELECT statements - never INSERT/UPDATE/DELETE/DROP.
- Use the exact column and table names given above.
"""
    response = llm.invoke(prompt)
    sql = response.content.strip()
    # Strip markdown fences if the model adds them anyway
    sql = re.sub(r"^```sql\s*|\s*```$", "", sql, flags=re.IGNORECASE).strip()
    return sql


def query_sql(question: str):
    """Full pipeline: question -> SQL -> execute -> results.
    Returns {"sql": str, "rows": list[dict], "error": str|None}."""
    sql = _generate_sql(question)

    # Safety check: only allow SELECT
    if not sql.strip().upper().startswith("SELECT"):
        return {"sql": sql, "rows": [], "error": "Refused: generated query was not a SELECT statement."}

    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(sql)
        rows = [dict(row) for row in cur.fetchall()]
        conn.close()
        return {"sql": sql, "rows": rows, "error": None}
    except sqlite3.Error as e:
        return {"sql": sql, "rows": [], "error": str(e)}


if __name__ == "__main__":
    result = query_sql("What are the main risk factors currently affecting Tata Consultancy Services (TCS), and how do these risks correlate with the trend in its latest quarterly net profit?")
    print("Generated SQL:", result["sql"])
    print("Error:", result["error"])
    print("Rows:")
    for row in result["rows"]:
        print(" ", row)
