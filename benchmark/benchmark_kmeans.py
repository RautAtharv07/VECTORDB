
import sys
import pathlib
import time
import numpy as np

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))

from core.index.kmeans import (
    initialize_centroids,
    initialize_centroids_kmeans_plus_plus,
    assign_clusters,
    update_centroids,
    calculate_inertia
)

K = 10
RUNS = 10
MAX_ITERATIONS = 100
TOLERANCE = 1e-4


def run_kmeans(vectors, initializer):
    start = time.perf_counter()

    centroids = initializer(vectors, K)

    for iteration in range(MAX_ITERATIONS):
        assignments = assign_clusters(vectors, centroids)

        new_centroids = update_centroids(
            vectors, assignments, K
        )

        movement = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids

        if movement < TOLERANCE:
            break

    assignments = assign_clusters(vectors, centroids)

    elapsed = time.perf_counter() - start
    inertia = calculate_inertia(vectors, centroids, assignments)

    return iteration + 1, inertia, elapsed * 1000


def benchmark(vectors, name, initializer):
    results = []

    for _ in range(RUNS):
        results.append(run_kmeans(vectors, initializer))

    iterations = np.mean([r[0] for r in results])
    inertia = np.mean([r[1] for r in results])
    latency = np.mean([r[2] for r in results])

    print(f"\n{name}")
    print(f"Average iterations: {iterations:.2f}")
    print(f"Average inertia:    {inertia:.2f}")
    print(f"Average time:       {latency:.2f} ms")


def main():
    np.random.seed(42)

    vectors = np.random.rand(1000, 384).astype(np.float32)

    benchmark(vectors, "Random Initialization", initialize_centroids)
    benchmark(
        vectors,
        "K-means++ Initialization",
        initialize_centroids_kmeans_plus_plus
    )


if __name__ == "__main__":
    main()
