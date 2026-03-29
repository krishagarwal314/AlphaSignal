from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.python import get_current_context
from datetime import datetime, timedelta
import yfinance as yf
import psycopg2

# using US stocks because for Indian stocks there are not many free apis for data fetching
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


def ensure_ticker(symbol: str, conn):
    """Insert ticker if it doesn't exist, return its id."""
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO tickers (symbol, is_watchlist) VALUES (%s, FALSE) ON CONFLICT (symbol) DO NOTHING",
        (symbol,)
    )
    cur.execute("SELECT id FROM tickers WHERE symbol = %s", (symbol,))
    ticker_id = cur.fetchone()[0]
    conn.commit()
    cur.close()
    return ticker_id


def fetch_and_store_yfinance():
    conn = psycopg2.connect(APP_DB_URL)
    symbols = get_requested_tickers(conn)

    for symbol in symbols:
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            snapshot_at = datetime.utcnow()

            ticker_id = ensure_ticker(symbol, conn)

            # Build a summary of key financials as the document content
            content = f"""
            {symbol} financial snapshot:

            - P/E ratio: {info.get("trailingPE")}
            - Market cap: {info.get("marketCap")}
            - Revenue: {info.get("totalRevenue")}
            - Debt to equity: {info.get("debtToEquity")}
            - 52 week high: {info.get("fiftyTwoWeekHigh")}
            - 52 week low: {info.get("fiftyTwoWeekLow")}
            - Current price: {info.get("currentPrice")}
            - Recommendation: {info.get("recommendationKey")}
            """

            cur = conn.cursor()
            cur.execute("""
                INSERT INTO documents (ticker_id, source, title, url, raw_content, published_at, indexed)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (url) DO NOTHING
            """, (
                ticker_id,
                "yfinance",
                f"{symbol} financial snapshot {snapshot_at.date()}",
                f"yfinance://{symbol}/{snapshot_at.date()}",
                content,
                snapshot_at,
                False,
            ))
            conn.commit()
            cur.close()
            print(f"Stored yfinance data for {symbol}")

        except Exception as e:
            print(f"Failed for {symbol}: {e}")
            conn.rollback()

    conn.close()


with DAG(
    dag_id="yfinance_ingest",
    default_args=default_args,
    description="Fetch",
    schedule="0 9 * * 1-5",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["ingestion", "yfinance"],
) as dag:

    fetch_task = PythonOperator(
        task_id="fetch_and_store_yfinance",
        python_callable=fetch_and_store_yfinance,
    )
