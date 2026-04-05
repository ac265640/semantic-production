FROM python:3.10-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y gcc

COPY requirements.txt .
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PIP_DEFAULT_TIMEOUT=100

RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# ✅ 🔥 PRE-DOWNLOAD MODEL (CRITICAL FIX)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# (Optional but recommended: cross-encoder too)
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"


# =====================

FROM python:3.10-slim

WORKDIR /app

RUN useradd -m appuser

COPY --from=builder /opt/venv /opt/venv
COPY app ./app
COPY main.py .

ENV PATH="/opt/venv/bin:$PATH"

# (Optional but useful)
ENV HF_HOME=/home/appuser/.cache/huggingface

RUN mkdir -p /app/data && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]