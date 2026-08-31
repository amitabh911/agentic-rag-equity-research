"""
data/create_db.py

Creates a small SQLite database of quarterly financials for our 5 demo
companies. This is synthetic-but-realistic data (not scraped) so we don't
depend on finding/cleaning real filings right now - you can swap in real
numbers later without changing any downstream code, since the schema stays
the same.

Run once: python data/create_db.py
Creates: data/financials.db
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "financials.db")

# Company, Quarter, Revenue (INR crore), Net Profit (INR crore), EPS (INR)
SAMPLE_DATA = [
    ("TCS", "Q1FY25", 61237, 12040, 33.2),
    ("TCS", "Q2FY25", 63437, 12380, 34.1),
    ("Infosys", "Q1FY25", 39315, 6368, 15.4),
    ("Infosys", "Q2FY25", 40986, 6506, 15.7),
    ("Reliance", "Q1FY25", 231784, 17448, 25.8),
    ("Reliance", "Q2FY25", 240357, 17394, 25.7),
    ("HDFC Bank", "Q1FY25", 41000, 16475, 21.6),
    ("HDFC Bank", "Q2FY25", 42500, 16820, 22.0),
    ("Tata Motors", "Q1FY25", 108048, 5566, 15.3),
    ("Tata Motors", "Q2FY25", 105129, 3450, 9.5),
]


def create_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS quarterly_financials")
    cur.execute("""
        CREATE TABLE quarterly_financials (
            company TEXT NOT NULL,
            quarter TEXT NOT NULL,
            revenue_cr REAL NOT NULL,
            net_profit_cr REAL NOT NULL,
            eps REAL NOT NULL
        )
    """)

    cur.executemany(
        "INSERT INTO quarterly_financials VALUES (?, ?, ?, ?, ?)",
        SAMPLE_DATA
    )

    conn.commit()
    conn.close()
    print(f"Created {DB_PATH} with {len(SAMPLE_DATA)} rows.")


if __name__ == "__main__":
    create_db()
