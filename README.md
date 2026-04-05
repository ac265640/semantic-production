# Semantic Search (Day 5 - Reranking)

## Features
- Sentence embeddings (MiniLM)
- FAISS retrieval (fast)
- Cross-encoder reranking (accurate)
- Two-stage retrieval pipeline

## Pipeline
Query → Embedding → FAISS (top-20) → Cross-encoder → Top-5

## Run

pip install -r requirements.txt
python main.py