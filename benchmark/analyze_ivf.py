
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from database.storage import (
    set_database_path,
    get_all_vectors
)

from core.index.ivf import IVFIndex


DB_PATH = "data/vectors_10k.db"
INDEX_PATH = "data/ivf_index_10k.json"


def analyze_clusters():

    set_database_path(DB_PATH)

    vectors = get_all_vectors()
    index = IVFIndex.load(INDEX_PATH)

    cluster_sizes = np.array([
        len(index.inverted_lists[i])
        for i in range(index.nlist)
    ])

    print("\n========== CLUSTER DISTRIBUTION ==========")

    print("Total vectors:", len(vectors))
    print("Total clusters:", index.nlist)

    print("Average cluster size:", np.mean(cluster_sizes))
    print("Minimum cluster size:", np.min(cluster_sizes))
    print("Maximum cluster size:", np.max(cluster_sizes))
    print("Standard deviation:", np.std(cluster_sizes))

    print("\nCluster sizes:")

    for cluster_id, size in enumerate(cluster_sizes):
        print(f"Cluster {cluster_id}: {size}")

    print("\n========== EMPTY CLUSTERS ==========")

    print("Empty clusters:", np.sum(cluster_sizes == 0))


if __name__ == "__main__":
    analyze_clusters()
