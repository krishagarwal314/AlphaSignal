"""Simple LangGraph router used by the Telegram bot."""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Optional, TypedDict

import psycopg2
import requests
from langgraph.graph import END, StateGraph

DB_URL = os.getenv("DATABASE_URL", "postgresql://admin:admin@postgres:5432/alpha")
BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:8000")
AIRFLOW_API_URL = os.getenv("AIRFLOW_API_URL", "http://airflow-webserver:8080/api/v1")
AIRFLOW_API_USER = os.getenv("AIRFLOW_API_USER", "admin")
AIRFLOW_API_PASS = os.getenv("AIRFLOW_API_PASS", "admin")
LOCAL_TZ = os.getenv("LOCAL_TZ", "Asia/Kolkata")

TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.-]{0,9}$")


def db():
    return psycopg2.connect(DB_URL)


def ensure_ticker(symbol: str, is_watchlist: bool = False) -> int:
    with db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO tickers (symbol, is_watchlist)
            VALUES (%s, %s)
            ON CONFLICT (symbol) DO UPDATE
            SET is_watchlist = tickers.is_watchlist OR EXCLUDED.is_watchlist
            """,
            (symbol, is_watchlist),
        )
        cur.execute("SELECT id FROM tickers WHERE symbol = %s", (symbol,))
        ticker_id = cur.fetchone()[0]
        conn.commit()
    return ticker_id


def list_watchlist():
    with db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT symbol FROM tickers WHERE is_watchlist = TRUE ORDER BY symbol")
        return [row[0] for row in cur.fetchall()]


def remove_ticker(symbol: str) -> bool:
    with db() as conn:
        cur = conn.cursor()
        cur.execute(
            "UPDATE tickers SET is_watchlist = FALSE WHERE symbol = %s RETURNING id",
            (symbol,),
        )
        if not cur.fetchone():
            return False
        conn.commit()
    return True


def trigger_refresh(ticker: str) -> bool:
    triggered = False
    for dag_id in ("news_ingest", "yfinance_ingest", "index_documents"):
        try:
            response = requests.post(
                f"{AIRFLOW_API_URL}/dags/{dag_id}/dagRuns",
                auth=(AIRFLOW_API_USER, AIRFLOW_API_PASS),
                json={"conf": {"ticker": ticker}},
                timeout=10,
            )
            response.raise_for_status()
            triggered = True
        except Exception as exc:
            print(f"[agent] failed to trigger {dag_id} for {ticker}: {exc}")
    return triggered


def fetch_rag_answer(ticker: str) -> tuple[str, list]:
    question = f"Latest financial + news update for {ticker}."

    try:
        response = requests.get(
            f"{BACKEND_URL}/search/rag",
            params={"q": question, "ticker": ticker, "size": 8, "mode": "hybrid"},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        return f"Search failed: {exc}", []

    answer = (data.get("answer") or "").strip()
    sources = data.get("sources") or data.get("results") or []

    if answer and sources:
        return answer, sources

    if sources:
        top = sources[0]
        fallback = top.get("content") or top.get("title") or f"No readable result for {ticker}."
        return fallback, sources

    return "", []


def pipeline_for_ticker(ticker: str) -> str:
    ticker = ticker.upper()
    if not TICKER_RE.fullmatch(ticker):
        return "Send a valid ticker symbol like AAPL."

    ensure_ticker(ticker, is_watchlist=False)
    answer, sources = fetch_rag_answer(ticker)
    if sources:
        return answer

    if trigger_refresh(ticker):
        return f"No indexed data found for {ticker} yet. Refresh triggered; retry in 1-2 minutes."

    return f"No indexed data found for {ticker}, and refresh could not be triggered."


def build_daily_summary() -> str:
    lines = [f"Daily update ({datetime.now().strftime('%Y-%m-%d')} {LOCAL_TZ})"]
    for symbol in list_watchlist():
        try:
            response = requests.get(
                f"{BACKEND_URL}/search/tickers",
                params={"ticker": symbol, "size": 1},
                timeout=20,
            )
            response.raise_for_status()
            results = response.json().get("results", [])
        except Exception:
            results = []

        if not results:
            lines.append(f"- {symbol}: no docs")
            continue

        doc = results[0]
        lines.append(
            f"- {symbol}: {doc.get('sentiment_label', 'n/a')} | {doc.get('title', '')}"
        )
    return "\n".join(lines)


class AgentState(TypedDict, total=False):
    user_input: str
    intent: str
    ticker: Optional[str]
    response: str


def parse_ticker(text: str) -> Optional[str]:
    candidate = text.strip().upper()
    if TICKER_RE.fullmatch(candidate):
        return candidate
    return None


def route(state: AgentState) -> AgentState:
    text = (state.get("user_input") or "").strip()
    lower = text.lower()

    if lower in {"/watchlist", "watchlist"}:
        return {"intent": "list"}
    if lower in {"/daily", "daily"}:
        return {"intent": "daily"}
    if lower.startswith("/add "):
        return {"intent": "add", "ticker": text.split(maxsplit=1)[1].upper()}
    if lower.startswith("/remove "):
        return {"intent": "remove", "ticker": text.split(maxsplit=1)[1].upper()}

    ticker = parse_ticker(text)
    if ticker:
        return {"intent": "ticker", "ticker": ticker}

    return {"intent": "fallback"}


def add_node(state: AgentState) -> AgentState:
    ticker = (state.get("ticker") or "").upper()
    if not TICKER_RE.fullmatch(ticker):
        return {"response": "Send a valid ticker symbol like AAPL."}
    ensure_ticker(ticker, is_watchlist=True)
    return {"response": f"Added {ticker}."}


def remove_node(state: AgentState) -> AgentState:
    ticker = (state.get("ticker") or "").upper()
    if not ticker:
        return {"response": "No ticker provided."}
    return {"response": f"Removed {ticker}." if remove_ticker(ticker) else f"{ticker} not found."}


def list_node(_: AgentState) -> AgentState:
    watchlist = list_watchlist()
    return {"response": "Watchlist: " + ", ".join(watchlist) if watchlist else "Watchlist empty."}


def daily_node(_: AgentState) -> AgentState:
    return {"response": build_daily_summary()}


def ticker_node(state: AgentState) -> AgentState:
    ticker = state.get("ticker") or ""
    return {"response": pipeline_for_ticker(ticker)}


def fallback(_: AgentState) -> AgentState:
    return {
        "response": "Try /add TICKER, /remove TICKER, /watchlist, /daily, or send a ticker symbol."
    }


def edge(state: AgentState) -> str:
    intent = state.get("intent", "fallback")
    return intent if intent in {"add", "remove", "list", "daily", "ticker"} else "fallback"


builder = StateGraph(AgentState)
builder.add_node("route", route)
builder.add_node("add", add_node)
builder.add_node("remove", remove_node)
builder.add_node("list", list_node)
builder.add_node("daily", daily_node)
builder.add_node("ticker", ticker_node)
builder.add_node("fallback", fallback)
builder.set_entry_point("route")
builder.add_conditional_edges(
    "route",
    edge,
    {
        "add": "add",
        "remove": "remove",
        "list": "list",
        "daily": "daily",
        "ticker": "ticker",
        "fallback": "fallback",
    },
)
for node in ("add", "remove", "list", "daily", "ticker", "fallback"):
    builder.add_edge(node, END)

app = builder.compile()


def run_text(text: str, thread_id: str = "default") -> str:
    del thread_id
    result = app.invoke({"user_input": text})
    return result.get("response", "")


def graph_ascii() -> str:
    return app.get_graph().draw_ascii()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LangGraph agents")
    parser.add_argument("text", nargs="?", help="message to run")
    parser.add_argument("--graph", action="store_true", help="print ascii graph")
    args = parser.parse_args()

    if args.graph:
        print(graph_ascii())
    else:
        print(run_text(args.text or "AAPL"))
