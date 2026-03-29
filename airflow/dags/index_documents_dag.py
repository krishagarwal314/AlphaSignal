from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.python import get_current_context
from datetime import datetime, timedelta
import psycopg2
from opensearchpy import OpenSearch, helpers
from fastembed import TextEmbedding

APP_DB_URL = "postgresql://admin:admin@postgres:5432/alpha"
OPENSEARCH_HOST = "http://opensearch:9200"

# embedding model
model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
BATCH_SIZE = 64

default_args = {
    "owner": "alphasignal",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

# Ensure index exists with vector mapping
def ensure_index(client):
    index_body = {
        "settings": {
            "index": {
                "number_of_shards": 1,
                "knn": True
            }
        },
        "mappings": {
            "properties": {
                "ticker": {"type": "keyword"},
                "source": {"type": "keyword"},
                "title": {"type": "text"},
                "content": {"type": "text"},
                "published_at": {"type": "date"},
                "sentiment_score": {"type": "float"},
                "sentiment_label": {"type": "keyword"},
                "relevance_score": {"type": "float"},
                "content_vector": {
                    "type": "knn_vector",
                    "dimension": 384,
                    "method": {
                        "name": "hnsw",
                        "engine": "nmslib",
                        "space_type": "cosinesimil"
                    }
                }
            }
        }
    }

    if not client.indices.exists(index="documents"):
        client.indices.create(index="documents", body=index_body)
        print("Created OpenSearch index")
    else:
        print("Index already exists")



# Fetch unindexed documents

def get_requested_ticker():
    try:
        context = get_current_context()
        conf = (context.get("dag_run") or {}).conf or {}
        ticker = (conf.get("ticker") or "").strip().upper()
        return ticker or None
    except Exception:
        return None


def fetch_unindexed_documents(conn, ticker=None):
    cur = conn.cursor()
    params = [BATCH_SIZE]
    query = """
        SELECT d.id, t.symbol, d.source, d.title, d.raw_content,
               d.published_at, d.sentiment_score, d.sentiment_label, d.relevance_score
        FROM documents d
        JOIN tickers t ON d.ticker_id = t.id
        WHERE d.indexed = FALSE
    """
    if ticker:
        query += " AND t.symbol = %s"
        params.insert(0, ticker)
    query += """
        ORDER BY d.id
        LIMIT %s
    """

    cur.execute(query, tuple(params))

    rows = cur.fetchall()
    cur.close()
    return rows


# Convert content to embedding friendly text

def build_text(title, content, source):
    if not content:
        return title or ""

    # yfinance content needs cleaning (JSON → text)
    if source == "yfinance":
        return f"{title}. {content}"

    # news content
    return f"{title}. {content}"


# Main indexing task
def embed_and_index():
    conn = psycopg2.connect(APP_DB_URL)
    client = OpenSearch([OPENSEARCH_HOST])
    ticker = get_requested_ticker()

    ensure_index(client)

    total_indexed = 0

    while True:
        rows = fetch_unindexed_documents(conn, ticker=ticker)

        if not rows:
            print("No more documents to index")
            break

        print(f"Processing batch of {len(rows)}")

        texts = []
        ids = []
        docs = []

        for row in rows:
            doc_id, ticker, source, title, content, published_at, sentiment_score, sentiment_label, relevance_score = row

            text = build_text(title, content, source)

            texts.append(text)
            ids.append(f"{source}_{doc_id}")

            docs.append({
                "ticker": ticker,
                "source": source,
                "title": title,
                "content": content,
                "published_at": published_at.isoformat() if published_at else None,
                "sentiment_score": sentiment_score,
                "sentiment_label": sentiment_label,
                "relevance_score": relevance_score
            })

        # batch embedding
        vectors = list(model.embed(texts))

        # build bulk actions
        actions = []
        for i in range(len(docs)):
            doc = docs[i]
            vector = vectors[i].tolist()

            doc["content_vector"] = vector

            actions.append({
                "_index": "documents",
                "_id": ids[i],
                "_source": doc
            })

        # bulk index
        helpers.bulk(client, actions)
        print(f"Indexed {len(actions)} documents")

        # mark as indexed
        cur = conn.cursor()
        cur.execute(
            "UPDATE documents SET indexed = TRUE WHERE id = ANY(%s)",
            ([row[0] for row in rows],)
        )
        conn.commit()
        cur.close()

        total_indexed += len(actions)

    conn.close()
    print(f"Total indexed: {total_indexed}")


# DAG definition
with DAG(
    dag_id="index_documents",
    default_args=default_args,
    description="Embed and index documents into OpenSearch",
    schedule="10 9 * * 1-5",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["indexing", "embeddings"],
) as dag:

    index_task = PythonOperator(
        task_id="embed_and_index_documents",
        python_callable=embed_and_index,
    )
