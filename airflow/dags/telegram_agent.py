import argparse
import os
import threading
import time
from typing import Dict, Optional

import requests

from langgraph_agents import build_daily_summary, fetch_rag_answer, parse_ticker, run_text

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
API = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}" if TELEGRAM_BOT_TOKEN else None
FOLLOW_UP_DELAY_SEC = int(os.getenv("TELEGRAM_FOLLOW_UP_DELAY_SEC", "30"))
FOLLOW_UP_ATTEMPTS = int(os.getenv("TELEGRAM_FOLLOW_UP_ATTEMPTS", "4"))
ACTIVE_FOLLOWUPS = set()
FOLLOW_UP_LOCK = threading.Lock()


def send_message(text: str, chat_id: Optional[str] = None) -> None:
    if not API:
        return
    cid = chat_id or TELEGRAM_CHAT_ID
    if not cid:
        return
    try:
        response = requests.post(
            f"{API}/sendMessage",
            json={"chat_id": cid, "text": text},
            timeout=10,
        )
        response.raise_for_status()
    except Exception as exc:
        print(f"[telegram] send failed: {exc}")


def fetch_updates(offset: Optional[int] = None, timeout: int = 25):
    if not API:
        return []
    params = {"timeout": timeout}
    if offset:
        params["offset"] = offset
    try:
        res = requests.get(f"{API}/getUpdates", params=params, timeout=timeout + 5)
        res.raise_for_status()
        return res.json().get("result", [])
    except Exception as exc:
        print(f"[telegram] update fetch failed: {exc}")
        return []


def refresh_reply_prefix(ticker: str) -> str:
    return f"No indexed data found for {ticker} yet. Refresh triggered"


def schedule_follow_up(chat_id: int, ticker: str) -> None:
    key = (str(chat_id), ticker)
    with FOLLOW_UP_LOCK:
        if key in ACTIVE_FOLLOWUPS:
            return
        ACTIVE_FOLLOWUPS.add(key)

    def worker():
        try:
            for _ in range(FOLLOW_UP_ATTEMPTS):
                time.sleep(FOLLOW_UP_DELAY_SEC)
                answer, sources = fetch_rag_answer(ticker)
                if sources:
                    send_message(answer, chat_id)
                    return
            send_message(
                f"Refresh for {ticker} is still in progress. Send {ticker} again in a minute.",
                chat_id,
            )
        finally:
            with FOLLOW_UP_LOCK:
                ACTIVE_FOLLOWUPS.discard(key)

    threading.Thread(target=worker, daemon=True).start()


def handle_update(update: Dict) -> None:
    msg = update.get("message") or update.get("edited_message")
    if not msg:
        return
    chat_id = msg["chat"]["id"]
    text = (msg.get("text") or "").strip()
    if not text:
        return
    if text.lower() in ("/start", "/help"):
        send_message("Send a ticker (AAPL) or /add TICKER, /remove TICKER, /watchlist, /daily.", chat_id)
        return
    if text.lower() == "/daily":
        send_message(build_daily_summary(), chat_id)
        return
    try:
        reply = run_text(text, thread_id=str(chat_id))
    except Exception as exc:
        print(f"[telegram] handler failed: {exc}")
        reply = "Request failed. Check the poller logs."
    send_message(reply, chat_id)
    ticker = parse_ticker(text)
    if ticker and reply.startswith(refresh_reply_prefix(ticker)):
        schedule_follow_up(chat_id, ticker)


def poll_updates():
    offset = None
    while True:
        for update in fetch_updates(offset):
            offset = update["update_id"] + 1
            try:
                handle_update(update)
            except Exception as exc:
                print(f"[telegram] update failed: {exc}")
        time.sleep(1)


# Airflow DAG for 09:20 push
try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    import pendulum

    with DAG(
        dag_id="telegram_daily_update",
        schedule="20 9 * * *",
        start_date=pendulum.datetime(2025, 1, 1, tz="Asia/Kolkata"),
        catchup=False,
        tags=["telegram"],
    ) as dag:
        PythonOperator(
            task_id="send_daily_snapshot",
            python_callable=lambda: send_message(build_daily_summary()),
        )
except ImportError:
    dag = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--poll", action="store_true")
    parser.add_argument("--daily", action="store_true")
    args = parser.parse_args()
    if args.daily:
        send_message(build_daily_summary())
    else:
        poll_updates()
