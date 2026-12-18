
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


def compare_metrics():

    set_database_path(DB_PATH)

    vectors = get_all_vectors()
    index = IVFIndex.load(INDEX_PATH)

    rng = np.random.default_rng(42)

    query_indices = rng.choice(
        len(vectors),
        size=min(NUM_QUERIES, len(vectors)),
        replace=False
    )

    queries = [
        np.asarray(vectors[i]["embedding"], dtype=np.float32)
        for i in query_indices
    ]

    # Map vector IDs to their cluster IDs.
    vector_to_cluster = {}

    for cluster_id, ids in index.inverted_lists.items():
        for vector_id in ids:
            vector_to_cluster[vector_id] = cluster_id

    # Calculate exact cosine top-K.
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

    centroids = index.centroids

    # Precompute centroid norms.
    centroid_norms = np.linalg.norm(
        centroids,
        axis=1
    )

    print("\n========== CLUSTER METRIC COMPARISON ==========")

    print(
        f"{'nprobe':<10}"
        f"{'Euclidean':<15}"
        f"{'Cosine':<15}"
    )

    for nprobe in NPROBE_VALUES:

        euclidean_recalls = []
        cosine_recalls = []

        for query, exact_ids in zip(queries, ground_truth):

            # Method A: Euclidean distance.
            euclidean_distances = np.linalg.norm(
                centroids - query,
                axis=1
            )

            euclidean_clusters = set(
                np.argsort(euclidean_distances)[:nprobe]
            )

            # Method B: Cosine similarity.
            query_norm = np.linalg.norm(query)

            similarities = (
                centroids @ query
            ) / (
                centroid_norms * query_norm
            )

            cosine_clusters = set(
                np.argsort(-similarities)[:nprobe]
            )

            # Evaluate which method selects the true neighbors' clusters.
            euclidean_matches = sum(
                vector_to_cluster[vector_id] in euclidean_clusters
                for vector_id in exact_ids
            )

            cosine_matches = sum(
                vector_to_cluster[vector_id] in cosine_clusters
                for vector_id in exact_ids
            )

            euclidean_recalls.append(
                euclidean_matches / len(exact_ids)
            )

            cosine_recalls.append(
                cosine_matches / len(exact_ids)
            )

        print(
            f"{nprobe:<10}"
            f"{np.mean(euclidean_recalls):<15.4f}"
            f"{np.mean(cosine_recalls):<15.4f}"
        )


if __name__ == "__main__":
    compare_metrics()
