FROM python:3.12-slim

WORKDIR /app

RUN pip install uv

# Install dependencies first so normal code edits do not invalidate this layer.
COPY pyproject.toml uv.lock README.md ./
RUN python - <<'PY' > /tmp/requirements.txt
import tomllib
from pathlib import Path

data = tomllib.loads(Path("pyproject.toml").read_text())
for dep in data["project"]["dependencies"]:
    print(dep)
PY
RUN uv pip install --system -r /tmp/requirements.txt

# Preload the embedding model once at build time.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2')"

COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
