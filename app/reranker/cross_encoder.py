from sentence_transformers import CrossEncoder
from app.config import settings
import numpy as np


class CrossEncoderReranker:
    def __init__(self):
        print("Loading cross-encoder...")
        self.model = CrossEncoder(settings.RERANKER_MODEL)

    def rerank(self, query, documents):
        pairs = [(query, doc) for doc in documents]
        scores = self.model.predict(pairs)
        scores = 1 / (1 + np.exp(-scores))  # sigmoid

        ranked = list(zip(documents, scores))
        ranked.sort(key=lambda x: x[1], reverse=True)

        return ranked