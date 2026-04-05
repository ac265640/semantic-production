from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

from app.models import *
from app.embeddings.embedder import Embedder
from app.vector_store.faiss_index import FAISSIndex
from app.vector_store.storage import load_index, save_index
from app.reranker.cross_encoder import CrossEncoderReranker
from app.search.search_engine import SearchEngine


class State:
    embedder = None
    index = None
    reranker = None
    engine = None


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        print("Loading models...")

        state.embedder = Embedder()
        dim = state.embedder.encode(["test"]).shape[1]

        state.index = FAISSIndex(dimension=dim, use_cosine=True)

        # ✅ LOAD EXISTING INDEX
        loaded_index, texts = load_index()

        if loaded_index is not None:
            print("Loaded existing FAISS index")
            state.index.index = loaded_index
            state.index.texts = texts
        else:
            print("Starting with empty index")

        state.reranker = CrossEncoderReranker()

        state.engine = SearchEngine(
            state.embedder,
            state.index,
            state.reranker
        )

        print("Startup complete")
        yield

    except Exception as e:
        raise RuntimeError(f"Startup failed: {e}")


app = FastAPI(lifespan=lifespan)


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    if not req.texts:
        raise HTTPException(400, "Empty texts")

    state.engine.add_documents(req.texts)

    # ✅ SAVE INDEX AFTER UPDATE
    save_index(state.index.index, state.index.texts)

    return EmbedResponse(
        embedded_count=len(req.texts),
        total_in_index=state.index.size()
    )


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if state.index.size() == 0:
        raise HTTPException(400, "Index is empty")

    results = state.engine.search(req.query, req.top_k)

    return SearchResponse(
        results=[
            SearchResult(text=r["text"], score=r["score"], rank=i + 1)
            for i, r in enumerate(results)
        ]
    )


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest):
    if not req.candidates:
        raise HTTPException(400, "Candidates empty")

    ranked = state.reranker.rerank(req.query, req.candidates)

    return RerankResponse(
        results=[
            SearchResult(text=doc, score=float(score), rank=i + 1)
            for i, (doc, score) in enumerate(ranked[:req.top_k])
        ]
    )


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        index_size=state.index.size(),
        models_loaded=all([
            state.embedder,
            state.reranker,
            state.engine
        ])
    )