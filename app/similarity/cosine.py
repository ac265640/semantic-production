import numpy as np


def cosine_similarity(vec_a, vec_b):
    dot = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    return dot / (norm_a * norm_b)


def cosine_similarity_batch(query_vec, matrix):
    """
    query_vec: (d,)
    matrix: (N, d)
    returns: (N,)
    """
    query_norm = query_vec / np.linalg.norm(query_vec)
    matrix_norm = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    return np.dot(matrix_norm, query_norm)