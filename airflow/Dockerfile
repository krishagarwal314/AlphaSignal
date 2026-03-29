FROM apache/airflow:2.9.0
# Core deps plus LangChain/LangGraph stack for telegram agent
RUN pip install \
    yfinance \
    psycopg2-binary \
    praw \
    duckduckgo-search \
    nsepython \
    opensearch-py \
    fastembed \
    langchain \
    langchain-groq \
    langgraph \
    grandalf

RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2')"
