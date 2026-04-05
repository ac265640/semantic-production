import time
from app.embeddings.embedder import Embedder
from app.data.corpus import corpus
from app.search.search_engine import SearchEngine
from app.reranker.cross_encoder import CrossEncoderReranker

embedder = Embedder()
reranker = CrossEncoderReranker()

query = "machine learning"

# FAISS only
engine_faiss = SearchEngine(embedder, corpus, reranker=None)
start = time.time()
engine_faiss.search(query)
print("FAISS only time:", time.time() - start)

# FAISS + reranking
engine_rerank = SearchEngine(embedder, corpus, reranker=reranker)
start = time.time()
engine_rerank.search(query)
print("FAISS + rerank time:", time.time() - start)