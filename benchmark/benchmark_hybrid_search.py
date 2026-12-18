
import sys
import time
import heapq
import pathlib
import numpy as np

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))

from core.vector import brute_force_search

DIMENSIONS = 384
DATASET_SIZES = [1000, 10000, 50000, 100000]
K_VALUES = [5, 10, 100, 1000]


def generate_dataset(size):
    dataset = []

    for i in range(size):
        dataset.append({
            "id": f"vec_{i}",
            "embedding": np.random.rand(DIMENSIONS).astype(np.float32),
            "metadata": {}
        })

    return dataset


def generate_query():
    return np.random.rand(DIMENSIONS).astype(np.float32)


# Original implementation: calculate similarities and sort everything.
def full_sort_search(query_vector, stored_vectors, k):
    query_norm = np.linalg.norm(query_vector)
    results = []

    for item in stored_vectors:
        vector = item["embedding"]
        vector_norm = np.linalg.norm(vector)

        if query_norm == 0 or vector_norm == 0:
            similarity = 0.0
        else:
            similarity = np.dot(query_vector, vector) / (
                query_norm * vector_norm
            )

        results.append({
            "id": item["id"],
            "similarity": float(similarity),
            "metadata": item["metadata"]
        })

    results.sort(key=lambda item: item["similarity"], reverse=True)
    return results[:k]


def benchmark(function, query, dataset, k, iterations=30):
    # Warmup
    function(query, dataset, k)

    start = time.perf_counter()

    for _ in range(iterations):
        function(query, dataset, k)

    elapsed = time.perf_counter() - start

    return (elapsed / iterations) * 1000


def main():
    print("\nCOMPLETE SEARCH: FULL SORT VS HYBRID TOP-K")
    print("-" * 85)
    print(
        f"{'Vectors':>10} | {'K':>5} | "
        f"{'Full Sort (ms)':>15} | {'Hybrid (ms)':>12} | "
        f"{'Speedup':>8} | {'Match':>6}"
    )
    print("-" * 85)

    for size in DATASET_SIZES:
        dataset = generate_dataset(size)
        query = generate_query()

        for k in K_VALUES:
            full_time = benchmark(
                full_sort_search, query, dataset, k
            )

            hybrid_time = benchmark(
                brute_force_search, query, dataset, k
            )

            full_results = full_sort_search(query, dataset, k)
            hybrid_results = brute_force_search(query, dataset, k)

            # Compare IDs and scores, allowing tiny floating-point differences.
            match = (
                [x["id"] for x in full_results]
                == [x["id"] for x in hybrid_results]
                and np.allclose(
                    [x["similarity"] for x in full_results],
                    [x["similarity"] for x in hybrid_results],
                    rtol=1e-5,
                    atol=1e-7
                )
            )

            speedup = full_time / hybrid_time

            print(
                f"{size:10} | {k:5} | "
                f"{full_time:15.3f} | {hybrid_time:12.3f} | "
                f"{speedup:7.2f}x | {str(match):>6}"
            )

        print("-" * 85)


if __name__ == "__main__":
    main()
