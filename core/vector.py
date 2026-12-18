from unittest import result

import numpy as np
import heapq

def serialize_vector(vector):
    vector = np.array(vector, dtype=np.float32)

    return vector.tobytes()


def deserialize_vector(data):
    return np.frombuffer(data, dtype=np.float32)

def cosine_similarity(norm_query_vector,vec1, vec2):
    dot_product = np.dot(vec1,vec2)
    #norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    if norm_query_vector==0 or norm_vec2==0:
        return 0.0
    return dot_product / (norm_query_vector*norm_vec2)


def brute_force_search(query_vector, stored_vectors, k=5):
    results = []

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")

    if query_vector is None or len(query_vector) == 0:
        raise ValueError("Query vector must not be None or empty")

    if len(stored_vectors) == 0:
        return results

    # Validate dimensions
    for item in stored_vectors:
        if len(query_vector) != len(item["embedding"]):
            raise ValueError("Vector dimensions do not match")

    # Calculate query norm once
    query_norm = np.linalg.norm(query_vector)

    # Calculate similarities
    for item in stored_vectors:
        vector = item["embedding"]
        vector_norm = np.linalg.norm(vector)

        if query_norm == 0 or vector_norm == 0:
            similarity = 0.0
        else:
            dot_product = np.dot(query_vector, vector)
            similarity = dot_product / (query_norm * vector_norm)

        # Create result
        result = {
            "id": item["id"],
            "text": item.get("text"),  # None if text is unavailable
            "similarity": float(similarity),
            "metadata": item.get("metadata", {})
        }

        results.append(result)

    # Strategy 1: Full sorting when all results are required
    if k >= len(results):
        results.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )
        return results

    # Strategy 2: Heap-based top-K selection
    top_k = heapq.nlargest(
        k,
        enumerate(results),
        key=lambda entry: (entry[1]["similarity"], -entry[0])
    )

    return [item for _, item in top_k]


def search_text(query, k=5):
    from core.embedding import embed_text
    from database.storage import get_all_vectors

    query_embedding = embed_text(query)
    stored_vectors = get_all_vectors()

    return brute_force_search(
        query_embedding,
        stored_vectors,
        k
    )

#temporary function 
def calculate_all_similarities(query_vector, stored_vectors):
    similarities = []
    norm_query_vector = np.linalg.norm(query_vector)
    if norm_query_vector == 0:
        raise ValueError("Query vector must not be a zero vector")
    for item in stored_vectors:
        similarity = cosine_similarity(
            norm_query_vector,
            query_vector,
            item["embedding"]
        )
        similarities.append(similarity)

    return similarities