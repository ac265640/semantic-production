import faiss
import numpy as np


class FAISSIndex:
    def __init__(self, dimension, use_cosine=False):
        """
        dimension: embedding size
        use_cosine: if True -> use IndexFlatIP with normalization
        """
        self.dimension = dimension
        self.use_cosine = use_cosine

        # DAY 4: choose index type
        if use_cosine:
            self.index = faiss.IndexFlatIP(dimension)  # cosine
        else:
            self.index = faiss.IndexFlatL2(dimension)  # L2

        self.is_trained = True  # Flat indexes don't need training

    def add(self, vectors):
        """
        vectors: (N, d)
        """
        # DAY 4: normalize if cosine
        if self.use_cosine:
            faiss.normalize_L2(vectors)

        self.index.add(vectors)

    def search(self, query_vector, top_k):
        """
        query_vector: (1, d)
        """
        # DAY 4: normalize query for cosine
        if self.use_cosine:
            faiss.normalize_L2(query_vector)

        distances, indices = self.index.search(query_vector, top_k)
        return distances, indices

    # DAY 4: persistence
    def save(self, path):
        faiss.write_index(self.index, path)

    def load(self, path):
        self.index = faiss.read_index(path)