from app.config import settings


class SearchEngine:
    def __init__(self, embedder, index, reranker=None):
        self.embedder = embedder
        self.index = index
        self.reranker = reranker

    def add_documents(self, texts):
        vectors = self.embedder.encode(texts).astype("float32")
        self.index.add(vectors, texts)

    def search(self, query, top_k):
        query_vec = self.embedder.encode([query]).astype("float32")

        candidates = self.index.search(
            query_vec,
            settings.TOP_K_RETRIEVE
        )

        if self.reranker:
            ranked = self.reranker.rerank(query, candidates)

            return [
                {"text": doc, "score": float(score)}
                for doc, score in ranked[:top_k]
            ]

        return [{"text": doc, "score": 0.0} for doc in candidates[:top_k]]