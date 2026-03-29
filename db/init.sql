CREATE TABLE IF NOT EXISTS tickers (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(20) UNIQUE NOT NULL,
    is_watchlist BOOLEAN DEFAULT FALSE,
    name VARCHAR(255),
    sector VARCHAR(100),
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    ticker_id INT REFERENCES tickers(id) ON DELETE CASCADE,
    source VARCHAR(50) NOT NULL,
    title TEXT,
    url TEXT UNIQUE,
    raw_content TEXT,
    published_at TIMESTAMP,
    ingested_at TIMESTAMP DEFAULT NOW(),
    sentiment_score FLOAT,
    sentiment_label VARCHAR(50),
    relevance_score FLOAT,
    indexed BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS chunks (
    id SERIAL PRIMARY KEY,
    document_id INT REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT,
    content TEXT NOT NULL,
    opensearch_id VARCHAR(255),
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS sentiment_scores (
    id SERIAL PRIMARY KEY,
    document_id INT REFERENCES documents(id) ON DELETE CASCADE,
    score FLOAT,
    label VARCHAR(20),
    model_used VARCHAR(100),
    scored_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS signals (
    id SERIAL PRIMARY KEY,
    ticker_id INT REFERENCES tickers(id) ON DELETE CASCADE,
    signal VARCHAR(20) NOT NULL,
    confidence FLOAT,
    reasoning TEXT,
    sources JSONB,
    generated_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tickers_symbol ON tickers(symbol);
CREATE INDEX IF NOT EXISTS idx_tickers_is_watchlist ON tickers(is_watchlist);
CREATE INDEX IF NOT EXISTS idx_documents_ticker_id ON documents(ticker_id);
CREATE INDEX IF NOT EXISTS idx_documents_indexed ON documents(indexed);
