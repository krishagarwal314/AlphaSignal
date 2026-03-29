from fastapi import APIRouter, Request, Query
from fastapi.responses import StreamingResponse
from typing import Optional
from fastembed import TextEmbedding
from langchain.chat_models import init_chat_model
import numpy as np
from redisvl.index import SearchIndex
from redisvl.query import VectorQuery
from redisvl.schema import IndexSchema
import hashlib
import json

SEMANTIC_CACHE_THRESHOLD = 0.92  #keeping it quite high to avoid false positives 
CACHE_TTL = 3600  # 1 hour

router = APIRouter(prefix="/search", tags=["search"])

#should be the same model used for indexing 
model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")

# LLM for rag
llm = init_chat_model("groq:llama-3.1-8b-instant", temperature=0)

#keeping business logic first 
def run_search(client, q, ticker=None, source=None, sentiment=None, size=10, mode="hybrid"):
    """Core search function — called by both route handlers and internally."""

    filters = []
    if ticker:
        filters.append({"term": {"ticker": ticker.upper()}})
    if source:
        filters.append({"term": {"source": source.lower()}})
    if sentiment:
        filters.append({"term": {"sentiment_label": sentiment}})

    if mode == "vector":
        # semantic vecor searchh 
        query_vector = list(model.embed([q]))[0].tolist()
        query = { 
            "size": size,
            "query": {
                "bool": {
                    "must": [{"knn": {"content_vector": {"vector": query_vector, "k": size}}}],
                    "filter": filters
                }
            },
            "_source": ["ticker", "source", "title", "content", "published_at", "sentiment_label", "sentiment_score", "relevance_score"]
        }
        response = client.search(index="documents", body=query)
        hits = response["hits"]["hits"]
        return {
            "total": response["hits"]["total"]["value"],
            "mode": "vector",
            "results": [{"id": hit["_id"], "score": hit["_score"], **hit["_source"]} for hit in hits]
        }

    elif mode == "bm25":
        # syntactic BM25 search with fuzziness (to allow for typos basically)
        query = {
            "size": size,
            "query": {
                "bool": {
                    "must": [{
                        "multi_match": {
                            "query": q,
                            "fields": ["title^2", "content"],
                            "type": "best_fields",
                            "fuzziness": "AUTO"
                        }
                    }],
                    "filter": filters
                }
            },
            "sort": ["_score", {"relevance_score": {"order": "desc"}}],
            "_source": ["ticker", "source", "title", "content", "published_at", "sentiment_label", "sentiment_score", "relevance_score"]
        }
        response = client.search(index="documents", body=query)
        hits = response["hits"]["hits"]
        return {
            "total": response["hits"]["total"]["value"],
            "mode": "bm25",
            "results": [{"id": hit["_id"], "score": hit["_score"], **hit["_source"]} for hit in hits]
        }

    else:
        # hybrid (with RRF merging)
        query_vector = list(model.embed([q]))[0].tolist()

        bm25_query = {
            "size": size,
            "query": {
                "bool": {
                    "must": [{
                        "multi_match": {
                            "query": q,
                            "fields": ["title^2", "content"],
                            "type": "best_fields",
                            "fuzziness": "AUTO"
                        }
                    }],
                    "filter": filters
                }
            },
            "_source": ["ticker", "source", "title", "content", "published_at", "sentiment_label", "sentiment_score", "relevance_score"]
        }

        vector_query = {
            "size": size,
            "query": {
                "bool": {
                    "must": [{"knn": {"content_vector": {"vector": query_vector, "k": size}}}],
                    "filter": filters
                }
            },
            "_source": ["ticker", "source", "title", "content", "published_at", "sentiment_label", "sentiment_score", "relevance_score"]
        }

        bm25_hits = client.search(index="documents", body=bm25_query)["hits"]["hits"]
        vector_hits = client.search(index="documents", body=vector_query)["hits"]["hits"]

        # RRF
        def reciprocal_rank_fusion(lists, k=60):
            scores = {}
            docs = {}
            for hit_list in lists:
                for rank, hit in enumerate(hit_list):
                    doc_id = hit["_id"]
                    scores[doc_id] = scores.get(doc_id, 0) + 1 / (rank + k)
                    docs[doc_id] = hit["_source"]
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            return ranked, docs

        ranked, docs_map = reciprocal_rank_fusion([bm25_hits, vector_hits])

        merged = [
            {"id": doc_id, "score": round(score, 6), **docs_map[doc_id]}
            for doc_id, score in ranked
        ]

        # always include the most recent yfinance financial snapshot
        news = [d for d in merged if d["source"] == "alphavantage"]
        finance = [d for d in merged if d["source"] == "yfinance"]

        final_results = []
        if finance:
            # pin latest financial doc at the top
            latest_finance = sorted(finance, key=lambda x: x.get("published_at") or "", reverse=True)[0]
            final_results.append(latest_finance)

        final_results.extend(news[:size - 1])
        final_results = final_results[:size]

        return {
            "total": len(final_results),
            "mode": "hybrid",
            "results": final_results
        }


def build_context(docs, k=5):
    """Format retrieved docs into a structured prompt context block."""
    docs = docs[:k]
    context_blocks = []

    for i, d in enumerate(docs):
        block = f"""[Source {i+1}]
Ticker: {d.get("ticker", "")}
Source: {d.get("source", "")}
Title: {d.get("title", "")}
Content: {d.get("content", "")}"""
        context_blocks.append(block)

    return "\n\n".join(context_blocks)


def select_diverse_docs(docs, k=5):
    """Ensure at least 1 financial doc is always included alongside news."""
    news = [d for d in docs if d["source"] == "alphavantage"]
    finance = [d for d in docs if d["source"] == "yfinance"]

    selected = []
    if finance:
        selected.append(finance[0])  # always include 1 financial snapshot
    selected.extend(news[:k - 1])

    return selected[:k]


def rag_stream_generator(q, docs):
    """Generator that streams LLM response token by token."""
    context = build_context(docs)

    prompt = f"""You are a financial analyst assistant.

Use ONLY the provided context to answer the question.
If the context doesn't contain enough information, say so.

Focus on:
- Financial performance and metrics
- Market sentiment
- Key events and developments

Context:
{context}

Question:
{q}

Answer:"""

    for chunk in llm.stream(prompt):
        if chunk.content:
            yield chunk.content



def get_or_create_cache_index(redis_client):
    """Create the semantic cache vector index in Redis if it doesn't exist."""
    schema = IndexSchema.from_dict({
        "index": {"name": "rag_cache", "prefix": "cache:"},
        "fields": [
            {"name": "query", "type": "text"},
            {"name": "ticker", "type": "tag"},
            {"name": "answer", "type": "text"},
            {"name": "sources", "type": "text"},
            {"name": "query_vector", "type": "vector", "attrs": {
                "dims": 384,
                "algorithm": "hnsw",
                "distance_metric": "cosine"
            }}
        ]
    })

    index = SearchIndex(schema, redis_client)

    try:
        index.create(overwrite=False)
    except Exception:
        pass  # index already exists

    return index

def semantic_cache_lookup(redis_client, q, ticker):
    try:
        index = get_or_create_cache_index(redis_client)

        import numpy as np
        query_vector = list(model.embed([q]))[0].tolist()
        vector_bytes = np.array(query_vector, dtype=np.float32).tobytes()

        vector_query = VectorQuery(
            vector=vector_bytes,
            vector_field_name="query_vector",
            return_fields=["query", "ticker", "answer", "sources"],
            num_results=1,
        )

        results = index.query(vector_query)

        if not results:
            return None

        top = results[0]
        similarity = 1 - float(top.get("vector_distance", 1))
        print(f"Cache similarity score: {similarity:.4f} for query: {q}")

        cached_ticker = top.get("ticker", "")
        ticker_matches = (cached_ticker == (ticker or ""))

        sources_raw = top.get("sources")
        sources = json.loads(sources_raw) if sources_raw else []
        if not sources:
            return None

        if similarity >= SEMANTIC_CACHE_THRESHOLD and ticker_matches:
            print(f"Semantic cache hit (similarity={similarity:.3f}) for: {q}")
            return {
                "answer": top["answer"],
                "sources": sources,
                "cached": True,
                "similarity": round(similarity, 4)
            }

        return None

    except Exception as e:
        print(f"Cache lookup error: {e}")
        return None

def semantic_cache_store(redis_client, q, ticker, answer, sources):
    """Store a RAG result in the semantic cache."""
    if not answer or not sources:
        return

    try:
        index = get_or_create_cache_index(redis_client)

        query_vector = list(model.embed([q]))[0].tolist()
        cache_id = hashlib.md5(f"{q}:{ticker}".encode()).hexdigest()

        # redisvl expects vector as bytes
        import numpy as np
        vector_bytes = np.array(query_vector, dtype=np.float32).tobytes()

        index.load([{
            "id": cache_id,
            "query": q,
            "ticker": ticker or "",
            "answer": answer,
            "sources": json.dumps(sources),
            "query_vector": vector_bytes,
        }], ttl=CACHE_TTL)

        print(f"Cached result for: {q}")

    except Exception as e:
        print(f"Cache store error: {e}")
# routes 

@router.get("/")
def search_documents(
    request: Request,
    q: str = Query(..., description="Search query"),
    ticker: Optional[str] = Query(None, description="Filter by ticker e.g. NVDA"),
    source: Optional[str] = Query(None, description="Filter by source: yfinance, alphavantage"),
    sentiment: Optional[str] = Query(None, description="Filter by sentiment label e.g. Bullish"),
    size: int = Query(10, description="Number of results to return"),
    mode: str = Query("hybrid", description="Search mode: bm25, vector, hybrid"),
):
    return run_search(request.app.state.os, q, ticker, source, sentiment, size, mode)


@router.get("/tickers")
def search_by_ticker(
    request: Request,
    ticker: str = Query(..., description="Ticker symbol e.g. NVDA"),
    size: int = Query(10),
):
    """Get all documents for a specific ticker, sorted by date."""
    client = request.app.state.os

    query = {
        "query": {"term": {"ticker": ticker.upper()}},
        "size": size,
        "sort": [{"published_at": {"order": "desc"}}],
        "_source": ["ticker", "source", "title", "published_at", "sentiment_label", "sentiment_score", "relevance_score"]
    }

    response = client.search(index="documents", body=query)
    hits = response["hits"]["hits"]

    return {
        "total": response["hits"]["total"]["value"],
        "results": [{"id": hit["_id"], **hit["_source"]} for hit in hits]
    }


@router.get("/sentiment")
def search_by_sentiment(
    request: Request,
    ticker: str = Query(..., description="Ticker symbol"),
    label: Optional[str] = Query(None, description="Bullish, Bearish, Neutral etc"),
):
    """Get sentiment summary for a ticker."""
    client = request.app.state.os

    query = {
        "query": {"term": {"ticker": ticker.upper()}},
        "size": 0,  # we only want aggregations, not documents
        "aggs": {
            "sentiment_breakdown": {"terms": {"field": "sentiment_label"}},
            "avg_sentiment_score": {"avg": {"field": "sentiment_score"}}
        }
    }

    response = client.search(index="documents", body=query)
    buckets = response["aggregations"]["sentiment_breakdown"]["buckets"]
    avg_score = response["aggregations"]["avg_sentiment_score"]["value"]

    return {
        "ticker": ticker.upper(),
        "total_articles": response["hits"]["total"]["value"],
        "avg_sentiment_score": round(avg_score, 4) if avg_score else None,
        "sentiment_breakdown": {b["key"]: b["doc_count"] for b in buckets}
    }



@router.get("/rag")
def rag_endpoint(
    request: Request,
    q: str = Query(...),
    ticker: Optional[str] = Query(None),
    size: int = Query(8),
    mode: str = Query("hybrid"),
):
    redis_client = request.app.state.redis

    # semantic cache lookup first
    cached = semantic_cache_lookup(redis_client, q, ticker)
    if cached:
        return cached

    # cache miss — run full RAG pipeline
    search_results = run_search(
        request.app.state.os,
        q,
        ticker=ticker,
        size=size,
        mode=mode,
    )
    docs = select_diverse_docs(search_results.get("results", []), k=min(size, 5))
    if not docs:
        target = ticker.upper() if ticker else "this query"
        return {
            "answer": f"No indexed data found for {target} yet.",
            "sources": [],
            "cached": False,
        }
    context = build_context(docs)

    prompt = f"""You are a financial analyst assistant.

Use ONLY the provided context to answer the question.
If the context doesn't contain enough information, say so.

Focus on financial performance, sentiment, and key events.

Context:
{context}

Question:
{q}

Answer:"""

    response = llm.invoke(prompt)

    result_answer = response.content

    # store in semantic cache
    semantic_cache_store(redis_client, q, ticker, result_answer, docs)

    return {
        "answer": result_answer,
        "sources": docs,
        "cached": False
    }

@router.get("/rag-stream")
def rag_stream_endpoint(
    request: Request,
    q: str = Query(..., description="Question to answer using streaming RAG"),
    ticker: Optional[str] = Query(None, description="Optional ticker to focus on e.g. NVDA"),
    size: int = Query(8),
    mode: str = Query("hybrid"),
):
    search_results = run_search(
        request.app.state.os,
        q,
        ticker=ticker,
        size=size,
        mode=mode,
    )
    docs = select_diverse_docs(search_results.get("results", []), k=min(size, 5))
    if not docs:
        target = ticker.upper() if ticker else "this query"
        return StreamingResponse(
            iter([f"No indexed data found for {target} yet."]),
            media_type="text/plain",
        )

    return StreamingResponse(
        rag_stream_generator(q, docs),
        media_type="text/plain"
    )
