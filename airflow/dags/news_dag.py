from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.python import get_current_context
from datetime import datetime, timedelta
import psycopg2
import os
import requests
import time

def get_all_tickers(conn):
    cur = conn.cursor()
    cur.execute("SELECT symbol FROM tickers WHERE is_watchlist = TRUE")
    rows = cur.fetchall()
    cur.close()
    return [r[0] for r in rows]


def get_requested_tickers(conn):
    try:
        context = get_current_context()
        conf = (context.get("dag_run") or {}).conf or {}
        ticker = (conf.get("ticker") or "").strip().upper()
        if ticker:
            return [ticker]
    except Exception:
        pass
    return get_all_tickers(conn)

APP_DB_URL = "postgresql://admin:admin@postgres:5432/alpha"

default_args = {
    "owner": "alphasignal",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

ALPHA_KEY = os.getenv("ALPHAVANTAGE_API_KEY")



def fetch_news_for_ticker(symbol: str, conn):
    cur = conn.cursor()

    # get ticker_id
    cur.execute("SELECT id FROM tickers WHERE symbol = %s", (symbol,))
    row = cur.fetchone()
    if not row:
        print(f"{symbol} not found")
        return
    ticker_id = row[0]

    url = "https://www.alphavantage.co/query"

    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": symbol, 
        "apikey": ALPHA_KEY,
        "limit": 50,
        "sort": "LATEST"    
    }

    res = requests.get(url, params=params, timeout=30)
    data = res.json()

    articles = data.get("feed", [])

    stored = 0
    skipped = 0

    for article in articles:
        try:
            # extract ticker-specific sentiment and relevance
            ticker_sentiment_list = article.get("ticker_sentiment", [])
            
            relevance = next(
                (float(t["relevance_score"]) for t in ticker_sentiment_list if t["ticker"] == symbol),
                0.0
            )

            # skip articles where this ticker is not the focus
            if relevance < 0.4:
                skipped += 1
                continue
            stored += 1

            # get ticker-specific sentiment (not overall article sentiment)
            ticker_sentiment_score = next(
                (float(t["ticker_sentiment_score"]) for t in ticker_sentiment_list if t["ticker"] == symbol),
                None
            )
            ticker_sentiment_label = next(
                (t["ticker_sentiment_label"] for t in ticker_sentiment_list if t["ticker"] == symbol),
                None
            )

            title = article.get("title")
            article_url = article.get("url")
            summary = article.get("summary")  # just the summary, not concatenated mess
            published_at = article.get("time_published")
            if published_at:
                published_at = datetime.strptime(published_at, "%Y%m%dT%H%M%S")

            cur.execute("""
                INSERT INTO documents (
                    ticker_id, source, title, url, raw_content, published_at,
                    sentiment_score, sentiment_label, relevance_score, indexed
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (url) DO NOTHING
            """, (
                ticker_id,
                "alphavantage",
                title,
                article_url,
                summary,
                published_at,
                ticker_sentiment_score,
                ticker_sentiment_label,
                relevance,
                False,
            ))

        except Exception as e:
            print(f"Error: {e}")
            conn.rollback()

    conn.commit()
    print(f"Stored {stored} | Skipped {skipped} low-relevance articles for {symbol}")
    cur.close()


def fetch_and_store_news():
    conn = psycopg2.connect(APP_DB_URL)
    symbols = get_requested_tickers(conn)

    for symbol in symbols:
        try:
            fetch_news_for_ticker(symbol, conn)
            time.sleep(1.2)  # rate limit buffer between ticker requests
        except Exception as e:
            print(f"Failed for {symbol}: {e}")
    conn.close()




with DAG(
    dag_id="news_ingest",
    default_args=default_args,
    description="Fetch + index news",
    schedule="0 9 * * 1-5",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["ingestion", "news"],
) as dag:

    fetch_task = PythonOperator(
        task_id="fetch_and_store_news",
        python_callable=fetch_and_store_news,
    )
