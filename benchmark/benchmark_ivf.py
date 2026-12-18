
import os
import time
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from database.storage import (
    set_database_path,
    get_all_vectors,
)
from core.vector import brute_force_search
from core.index.ivf import IVFIndex


# ==================================================
# CONFIGURATION
# ==================================================

DB_PATH = "data/vectors_10k.db"
INDEX_PATH = "data/ivf_index_10k.json"

NLIST = 100
NPROBE_VALUES = [1, 5, 10, 20, 50, 100]

K = 10
NUM_QUERIES = 100
REPEATS = 3
RANDOM_SEED = 42


# ==================================================
# DATASET
# ==================================================

def load_data():

    set_database_path(DB_PATH)

    vectors = get_all_vectors()

    if not vectors:
        raise ValueError("Database contains no vectors")

    return vectors


# ==================================================
# INDEX CONSTRUCTION
# ==================================================

def build_index(vectors):

    print("\n========== INDEX CONSTRUCTION ==========")

    embeddings = np.asarray(
        [vector["embedding"] for vector in vectors],
        dtype=np.float32
    )

    index = IVFIndex(
        nlist=NLIST,
        nprobe=min(10, NLIST)
    )

    start = time.perf_counter()

    index.train()
    index.build()

    build_time = (time.perf_counter() - start) * 1000

    index.save(INDEX_PATH)

    print(f"Vectors indexed: {index.indexed_vector_count}")
    print(f"Number of clusters: {index.nlist}")
    print(f"Index build time: {build_time:.3f} ms")
    print(f"Index saved: {INDEX_PATH}")

    return index, build_time


def load_or_build_index(vectors):

    if os.path.exists(INDEX_PATH):

        print("\nLoading existing IVF index...")

        index = IVFIndex.load(INDEX_PATH)

        valid_index = (
            index.indexed_vector_count == len(vectors)
            and index.nlist == NLIST
            and index.is_trained
            and bool(index.inverted_lists)
        )

        if valid_index:
            print("Existing index is valid.")
            return index, None

        print("Existing index is stale or has incorrect configuration.")
        print("Rebuilding index...")

    return build_index(vectors)


# ==================================================
# GROUND TRUTH
# ==================================================

def calculate_ground_truth(vectors, queries, k):

    print("\n========== GROUND TRUTH ==========")

    ground_truth = []

    for query in queries:

        results = brute_force_search(
            query_vector=query,
            stored_vectors=vectors,
            k=k
        )

        ground_truth.append(
            [result["id"] for result in results]
        )

    print("Exact ground truth calculated.")

    return ground_truth


# ==================================================
# CANDIDATE COUNT
# ==================================================

def get_candidate_count(index, query):

    distances = np.linalg.norm(
        index.centroids - query,
        axis=1
    )

    nearest_clusters = np.argsort(distances)[:index.nprobe]

    candidate_ids = []

    for cluster_id in nearest_clusters:

        candidate_ids.extend(
            index.inverted_lists[int(cluster_id)]
        )

    return len(candidate_ids)


# ==================================================
# RECALL
# ==================================================

def calculate_recall(exact_ids, approximate_ids):

    if not exact_ids:
        return 0.0

    matches = set(exact_ids).intersection(
        set(approximate_ids)
    )

    return len(matches) / len(exact_ids)


# ==================================================
# SEARCH BENCHMARK
# ==================================================

def benchmark_search(index, vectors, queries, ground_truth):

    print("\n========== IVF SEARCH BENCHMARK ==========")

    k = min(K, len(vectors))

    print(
        f"{'nprobe':<10}"
        f"{'Recall@K':<12}"
        f"{'Avg(ms)':<12}"
        f"{'P50(ms)':<12}"
        f"{'P95(ms)':<12}"
        f"{'Candidates':<14}"
        f"{'Reduction':<12}"
    )

    # Warm-up before actual measurements.
    index.nprobe = min(10, index.nlist)
    index.search(queries[0], k=k)

    for nprobe in NPROBE_VALUES:

        if nprobe > index.nlist:
            continue

        index.nprobe = nprobe

        recalls = []
        latencies = []
        candidate_counts = []

        for i, query in enumerate(queries):

            candidate_count = get_candidate_count(
                index,
                query
            )

            candidate_counts.append(candidate_count)

            # Repeat searches for more stable timing.
            for _ in range(REPEATS):

                start = time.perf_counter()

                results = index.search(
                    query_vector=query,
                    k=k
                )

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                latencies.append(elapsed)

            approximate_ids = [
                result["id"] for result in results
            ]

            recall = calculate_recall(
                ground_truth[i],
                approximate_ids
            )

            recalls.append(recall)

        avg_recall = np.mean(recalls)
        avg_latency = np.mean(latencies)
        p50_latency = np.percentile(latencies, 50)
        p95_latency = np.percentile(latencies, 95)

        avg_candidates = np.mean(candidate_counts)

        reduction = (
            1 - avg_candidates / len(vectors)
        ) * 100

        print(
            f"{nprobe:<10}"
            f"{avg_recall:<12.4f}"
            f"{avg_latency:<12.3f}"
            f"{p50_latency:<12.3f}"
            f"{p95_latency:<12.3f}"
            f"{avg_candidates:<14.1f}"
            f"{reduction:<12.2f}%"
        )


# ==================================================
# BRUTE FORCE BASELINE
# ==================================================

def benchmark_database_brute_force(queries):

    print("\n========== DATABASE BRUTE FORCE BASELINE ==========")

    latencies = []

    for query in queries:

        for _ in range(REPEATS):

            start = time.perf_counter()

            # Fetch and deserialize ALL vectors from SQLite.
            stored_vectors = get_all_vectors()

            # Calculate similarities and retrieve top K.
            brute_force_search(
                query_vector=query,
                stored_vectors=stored_vectors,
                k=K
            )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed)

    print(f"Average latency: {np.mean(latencies):.3f} ms")
    print(f"P50 latency: {np.percentile(latencies, 50):.3f} ms")
    print(f"P95 latency: {np.percentile(latencies, 95):.3f} ms")
    print("Recall: 1.0000 (exact search)")

def benchmark_brute_force(vectors, queries, ground_truth):

    print("\n========== BRUTE FORCE BASELINE ==========")

    latencies = []

    for query in queries:

        for _ in range(REPEATS):

            start = time.perf_counter()

            brute_force_search(
                query_vector=query,
                stored_vectors=vectors,
                k=min(K, len(vectors))
            )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed)

    print(f"Average latency: {np.mean(latencies):.3f} ms")
    print(f"P50 latency: {np.percentile(latencies, 50):.3f} ms")
    print(f"P95 latency: {np.percentile(latencies, 95):.3f} ms")
    print("Recall: 1.0000 (exact ground truth)")


# ==================================================
# MAIN
# ==================================================

def benchmark():

    print("Loading 10K dataset...")

    vectors = load_data()

    print(f"Total vectors: {len(vectors)}")
    print(f"Vector dimensions: {len(vectors[0]['embedding'])}")

    # Build or load index. Build time is measured separately.
    index, build_time = load_or_build_index(vectors)

    if index.indexed_vector_count != len(vectors):
        raise ValueError("Index vector count does not match database")

    # Prepare queries.
    rng = np.random.default_rng(RANDOM_SEED)

    query_indices = rng.choice(
        len(vectors),
        size=min(NUM_QUERIES, len(vectors)),
        replace=False
    )

    queries = [
        np.asarray(
            vectors[i]["embedding"],
            dtype=np.float32
        )
        for i in query_indices
    ]

    print(f"\nQueries: {len(queries)}")
    print(f"K: {K}")
    print(f"Index build time: {build_time if build_time is not None else 'Not measured (loaded existing index)'}")

    # Ground truth is computed outside timed IVF search.
    ground_truth = calculate_ground_truth(
        vectors,
        queries,
        min(K, len(vectors))
    )

    # Search performance.
    benchmark_search(
        index,
        vectors,
        queries,
        ground_truth
    )
    benchmark_database_brute_force(queries)
    # Exact baseline.
    benchmark_brute_force(
        vectors,
        queries,
        ground_truth
    )


if __name__ == "__main__":
    benchmark()
