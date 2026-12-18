
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from database.storage import (
    set_database_path,
    get_all_vectors
)

from core.index.ivf import IVFIndex
from core.vector import brute_force_search


DB_PATH = "data/vectors_10k.db"
INDEX_PATH = "data/ivf_index_10k.json"

NPROBE_VALUES = [1, 5, 10, 20, 50, 100]
K = 10
NUM_QUERIES = 100


def analyze_recall():

    set_database_path(DB_PATH)

    vectors = get_all_vectors()
    index = IVFIndex.load(INDEX_PATH)

    rng = np.random.default_rng(42)

    query_indices = rng.choice(
        len(vectors),
        size=NUM_QUERIES,
        replace=False
    )

    queries = [
        np.asarray(vectors[i]["embedding"], dtype=np.float32)
        for i in query_indices
    ]

    # Map each vector ID to its cluster.
    vector_to_cluster = {}

    for cluster_id, ids in index.inverted_lists.items():

        for vector_id in ids:
            vector_to_cluster[vector_id] = cluster_id

    # Exact cosine ground truth.
    ground_truth = []

    for query in queries:

        results = brute_force_search(
            query_vector=query,
            stored_vectors=vectors,
            k=K
        )

        ground_truth.append(
            [result["id"] for result in results]
        )

    print("\n========== CLUSTER SELECTION ANALYSIS ==========")

    print(
        f"{'nprobe':<12}"
        f"{'Selection Recall':<20}"
    )

    for nprobe in NPROBE_VALUES:

        selected_recall = []

        for query, exact_ids in zip(queries, ground_truth):

            # Select nearest centroids using IVF's metric.
            distances = np.linalg.norm(
                index.centroids - query,
                axis=1
            )

            selected_clusters = np.argsort(distances)[:nprobe]

            selected_clusters = set(
                int(cluster_id)
                for cluster_id in selected_clusters
            )

            # Count exact neighbors already inside selected clusters.
            matches = sum(
                1
                for vector_id in exact_ids
                if vector_to_cluster[vector_id] in selected_clusters
            )

            selected_recall.append(matches / len(exact_ids))

        print(
            f"{nprobe:<12}"
            f"{np.mean(selected_recall):.4f}"
        )


if __name__ == "__main__":
    analyze_recall()
