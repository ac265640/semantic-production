import faiss


class FAISSIndex:
    def __init__(self, dimension, use_cosine=False):
        self.dimension = dimension
        self.use_cosine = use_cosine
        self.texts = []

        if use_cosine:
            self.index = faiss.IndexFlatIP(dimension)
        else:
            self.index = faiss.IndexFlatL2(dimension)

    def add(self, vectors, texts):
        if self.use_cosine:
            faiss.normalize_L2(vectors)

        self.index.add(vectors)
        self.texts.extend(texts)

    def search(self, query_vector, top_k):
        if self.use_cosine:
            faiss.normalize_L2(query_vector)

        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for idx in indices[0]:
            if idx < len(self.texts):
                results.append(self.texts[idx])

        return results

    def size(self):
        return self.index.ntotal