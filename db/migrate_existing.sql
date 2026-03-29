ALTER TABLE IF EXISTS tickers
    ADD COLUMN IF NOT EXISTS is_watchlist BOOLEAN;

UPDATE tickers
SET is_watchlist = TRUE
WHERE is_watchlist IS NULL;

ALTER TABLE IF EXISTS tickers
    ALTER COLUMN is_watchlist SET DEFAULT FALSE;

ALTER TABLE IF EXISTS documents
    ADD COLUMN IF NOT EXISTS sentiment_score FLOAT,
    ADD COLUMN IF NOT EXISTS sentiment_label VARCHAR(50),
    ADD COLUMN IF NOT EXISTS relevance_score FLOAT,
    ADD COLUMN IF NOT EXISTS indexed BOOLEAN DEFAULT FALSE;

CREATE INDEX IF NOT EXISTS idx_tickers_symbol ON tickers(symbol);
CREATE INDEX IF NOT EXISTS idx_tickers_is_watchlist ON tickers(is_watchlist);
CREATE INDEX IF NOT EXISTS idx_documents_ticker_id ON documents(ticker_id);
CREATE INDEX IF NOT EXISTS idx_documents_indexed ON documents(indexed);
