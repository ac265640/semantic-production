# 🚀 Semantic Search API (Production-Ready)

A **two-stage semantic search system** built with FastAPI, FAISS, and Transformer models.
This project demonstrates how modern AI systems perform **fast retrieval + accurate reranking** — the same architecture used in real-world systems like search engines and RAG pipelines.

---

# 🧠 Features

* 🔎 Semantic search using Sentence Transformers
* ⚡ Fast vector retrieval with FAISS
* 🎯 Cross-encoder reranking for accuracy
* 🌐 FastAPI-based REST API
* 🐳 Dockerized for reproducibility
* 💾 Persistent FAISS index using volumes
* ⚙️ Configurable via `.env`

---

# 🏗️ Architecture

```
Client (HTTP / curl / frontend)
        ↓
FastAPI (API layer)
        ↓
Search Engine
   ↓            ↓
Embedder     Reranker
   ↓            ↑
     FAISS Vector Store
            ↓
        Disk (data/)
```

---

# ⚡ Quick Start (3 Commands)

```bash
git clone <your-repo-url>
cd semantic-search-api
docker-compose up --build
```

👉 API will be live at:
http://localhost:8000/docs

---

# 🐳 Docker Setup

### Services

* **api** → FastAPI application

### Volumes

* `./data` → FAISS persistence
* `./hf_cache` → HuggingFace model cache

---

# 📁 Project Structure

```
semantic-search-api/
│
├── app/
│   ├── api.py
│   ├── config.py
│   ├── models.py
│   │
│   ├── embeddings/
│   ├── vector_store/
│   ├── reranker/
│   ├── search/
│   └── data/
│
├── data/                # FAISS index (persistent)
├── hf_cache/            # HuggingFace cache
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── main.py
└── README.md
```

---

# 🔌 API Endpoints

---

## 1. Health Check

```bash
curl http://localhost:8000/health
```

### Response

```json
{
  "status": "ok",
  "index_size": 0,
  "models_loaded": true
}
```

---

## 2. Embed Documents

```bash
curl -X POST http://localhost:8000/embed \
-H "Content-Type: application/json" \
-d '{"texts": ["AI is amazing", "Machine learning is powerful"]}'
```

---

## 3. Search

```bash
curl -X POST http://localhost:8000/search \
-H "Content-Type: application/json" \
-d '{"query": "AI", "top_k": 3}'
```

---

## 4. Rerank

```bash
curl -X POST http://localhost:8000/rerank \
-H "Content-Type: application/json" \
-d '{
  "query": "AI",
  "candidates": ["AI is cool", "Bananas are yellow"],
  "top_k": 2
}'
```

---

# ⚙️ Configuration (.env)

```
EMBEDDING_MODEL=all-MiniLM-L6-v2
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
TOP_K_RETRIEVE=20
TOP_K_RERANK=5
HF_TOKEN=your_huggingface_token
```

---

# 📊 Performance

| Stage        | Latency     |
| ------------ | ----------- |
| Embedding    | ~10–20 ms   |
| FAISS Search | ~2–5 ms     |
| Reranking    | ~300–500 ms |
| Total        | ~400–600 ms |

---

# 🧠 How It Works

### Step 1 — Embedding

Text → vector representation

### Step 2 — Retrieval (FAISS)

Fast similarity search → top-k candidates

### Step 3 — Reranking

Cross-encoder scores relevance more accurately

---

# 🔥 Why Two-Stage Retrieval?

| Approach           | Problem      |
| ------------------ | ------------ |
| Only embeddings    | Low accuracy |
| Only cross-encoder | Too slow     |

👉 Solution:

* FAISS → fast filtering
* CrossEncoder → precise ranking

---

# 💾 Persistence

* FAISS index is saved to `data/`
* Automatically loaded on startup
* Survives container restarts

---

# 🐳 Why Docker?

* Reproducible environment
* No dependency conflicts
* Easy deployment (AWS / GCP / Render)

---

# 🚀 Future Improvements

* Async batching for reranking
* GPU acceleration
* FAISS IVF index (scaling)
* Authentication & rate limiting
* Monitoring (Prometheus + Grafana)

---

# 🎯 Use Cases

* AI search engines
* RAG pipelines (ChatGPT-style apps)
* Document retrieval systems
* Recommendation systems

---

# 🧠 Key Takeaways

This project demonstrates:

* Production ML system design
* Two-stage retrieval architecture
* Vector databases (FAISS)
* API + Docker deployment

---

# 👨‍💻 Author

Amit Singh Chauhan
B.Tech CSE (AI/ML) — VIT Chennai

---

# ⭐ If you found this useful

Give this repo a star ⭐
