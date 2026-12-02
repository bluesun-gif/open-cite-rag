FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY data ./data
COPY eval ./eval

RUN pip install --no-cache-dir -e .

ENV OPEN_CITE_HOST=0.0.0.0 \
    OPEN_CITE_PORT=8090 \
    OPEN_CITE_CORPUS_DIR=/app/data/corpus \
    OPEN_CITE_DB_PATH=/app/data/index.sqlite3

EXPOSE 8090

CMD ["open-cite-rag", "serve", "--host", "0.0.0.0", "--port", "8090"]
