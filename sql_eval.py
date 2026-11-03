"""SQL comparison helpers for evaluation (no heavy dependencies)."""
import re
import sqlite3
import time
from collections import Counter
from typing import Optional


def normalize_sql(sql: str) -> str:
    """Normalize a SQL string for exact-match comparison.

    Lowercases everything, unifies quotes, collapses whitespace, normalizes spacing
    around punctuation and drops a trailing semicolon. This is stricter than
    Spider's official component-based exact match: logically equivalent queries
    written differently (e.g. reordered conditions or aliases) still count as different.
    """
    s = sql.strip().rstrip(";").strip()
    s = s.replace('"', "'").lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*([(),])\s*", r"\1", s)
    s = re.sub(r"\s*(<=|>=|!=|<>|=|<|>)\s*", r" \1 ", s)
    s = re.sub(r",", ", ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def exact_match(pred: str, gold: str) -> bool:
    return normalize_sql(pred) == normalize_sql(gold)


def _run(conn: sqlite3.Connection, sql: str, timeout_s: float):
    deadline = time.monotonic() + timeout_s
    # Abort long-running queries
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.set_progress_handler(None, 0)


def execution_match(pred: str, gold: str, db_path: str, timeout_s: float = 10.0) -> Optional[bool]:
    """Run both queries on the SQLite database and compare their results.

    Rows are compared as a multiset, or in order when the gold query has ORDER BY.
    Returns None if the gold query itself fails (an unusable example), and False if
    the prediction fails or returns a different result.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode(errors="replace")
    try:
        try:
            gold_rows = _run(conn, gold, timeout_s)
        except sqlite3.Error:
            return None
        try:
            pred_rows = _run(conn, pred, timeout_s)
        except sqlite3.Error:
            return False
    finally:
        conn.close()

    if "order by" in gold.lower():
        return pred_rows == gold_rows
    return Counter(pred_rows) == Counter(gold_rows)
