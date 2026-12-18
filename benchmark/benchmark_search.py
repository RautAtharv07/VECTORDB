
import numpy as np
import time
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.vector import (
    brute_force_search,
    calculate_all_similarities
)

DIMENSIONS = 384

DATASET_SIZES = [1_000, 10_000, 50_000, 100_000]


def generate_dataset(size):
    vectors = []

    for i in range(size):
        embedding = np.random.rand(DIMENSIONS).astype(np.float32)

        vectors.append({
            "id": f"vec_{i}",
            "embedding": embedding,
            "metadata": {}
        })

    return vectors


def generate_query():
    return np.random.rand(DIMENSIONS).astype(np.float32)

def benchmark_search(dataset, query, iterations=10):
    # Warm-up: avoid measuring initial execution overhead.
    brute_force_search(query, dataset, k=5)

    execution_times = []

    for _ in range(iterations):
        start = time.perf_counter()

        brute_force_search(query, dataset, k=5)

        end = time.perf_counter()

        execution_times.append((end - start) * 1000)

    average_latency = sum(execution_times) / len(execution_times)

    return average_latency

def benchmark_similarity(dataset, query, iterations=10):
    # Warm-up
    calculate_all_similarities(query, dataset)

    execution_times = []

    for _ in range(iterations):
        start = time.perf_counter()

        calculate_all_similarities(query, dataset)

        end = time.perf_counter()

        execution_times.append((end - start) * 1000)

    return sum(execution_times) / len(execution_times)

if __name__ == "__main__":
    for size in DATASET_SIZES:
        dataset = generate_dataset(size)
        query = generate_query()

        search_latency = benchmark_search(dataset, query)
        similarity_latency = benchmark_similarity(dataset, query)

        print(
            f"Vectors: {size:>7} | "
            f"Full Search: {search_latency:.3f} ms | "
            f"Similarity: {similarity_latency:.3f} ms"
        )


