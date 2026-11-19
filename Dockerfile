FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/huggingface \
    HOME=/tmp

WORKDIR /app

COPY requirements-runtime.txt ./requirements-runtime.txt
RUN python -m pip install --no-cache-dir -r requirements-runtime.txt

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-zh-v1.5', device='cpu')"

COPY app ./app
COPY streamlit_app.py ./streamlit_app.py
COPY demo/portfolio-v1 ./demo/portfolio-v1
COPY scripts/build_source_corpus_index.py ./scripts/build_source_corpus_index.py
COPY scripts/verify_portfolio_source_corpus.py ./scripts/verify_portfolio_source_corpus.py

RUN python ./scripts/verify_portfolio_source_corpus.py \
    && python ./scripts/build_source_corpus_index.py --allow-local-embedding-model

RUN useradd --create-home --uid 10001 --user-group appuser \
    && mkdir -p /app/data/knowledge_base \
    && chown -R appuser:appuser /app/data/knowledge_base /app/.runtime

USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=6 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
