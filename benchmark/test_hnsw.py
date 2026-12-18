"""
HNSW test and benchmark suite.

Run from the project root:
    python benchmark/test_hnsw.py

Expected project layout:
    project/
        hnsw.py
        benchmark/
            test_hnsw.py

This file tests the HNSWIndex implementation and measures recall against
exact brute-force squared-L2 search. Recall is reported, not hard-coded
as a pass/fail threshold, because it depends on the graph and parameters.
"""

import random
import sys
from collections import deque
from pathlib import Path

import numpy as np

# Allow running this file directly from the project root or benchmark folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hnsw import HNSWIndex


# ---------------------------------------------------------------------------
# Test configuration
# ---------------------------------------------------------------------------

NUM_VECTORS = 1_000
DIMENSION = 384
K = 10
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Exact ground truth and metrics
# ---------------------------------------------------------------------------

def exact_top_k(data, ids, query, k):
    """Return the IDs of the exact k nearest vectors using squared L2."""
    distances = np.sum((data - query) ** 2, axis=1)
    k = min(k, len(data))
    indices = np.argpartition(distances, k - 1)[:k]
    indices = indices[np.argsort(distances[indices])]
    return [ids[i] for i in indices]


def recall_at_k(index, data, ids, queries, k=10, ef_search=100):
    """
    Average Recall@k across multiple queries.

    Recall@k = |approximate results intersect exact results| / k
    """
    if len(data) == 0:
        raise ValueError("Cannot calculate recall on an empty dataset.")

    recalls = []

    for query in queries:
        exact_ids = set(exact_top_k(data, ids, query, k))
        approximate_results = index.search(
            query, k=k, ef_search=max(k, ef_search)
        )
        approximate_ids = {item["id"] for item in approximate_results}

        recalls.append(len(exact_ids & approximate_ids) / len(exact_ids))

    return float(np.mean(recalls))


def print_test(name, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"[{status}] {name}{suffix}")


# ---------------------------------------------------------------------------
# Main test suite
# ---------------------------------------------------------------------------

def run_tests():
    print("=" * 72)
    print("HNSW TEST SUITE")
    print("=" * 72)

    rng = np.random.default_rng(RANDOM_SEED)
    random.seed(RANDOM_SEED)

    index = HNSWIndex(M=16, ef_construction=200, ef_search=100)

    vectors = []
    for i in range(NUM_VECTORS):
        vector = rng.random(DIMENSION, dtype=np.float32)
        vector_id = f"vec_{i}"
        index.insert(vector_id, vector)
        vectors.append({"id": vector_id, "embedding": vector})

    data = np.asarray(
        [item["embedding"] for item in vectors], dtype=np.float32
    )
    ids = [item["id"] for item in vectors]

    # TEST 1 — Insert vectors.
    passed = len(index.nodes) == NUM_VECTORS
    print_test(
        "TEST 1: Insert 1,000 vectors",
        passed,
        f"{len(index.nodes)} vectors stored",
    )
    assert passed

    # TEST 2 — Entry point.
    passed = (
        index.entry_point is not None
        and index.entry_point in index.nodes
        and index.max_level >= 0
    )
    print_test("TEST 2: Entry point is valid", passed)
    assert passed

    # TEST 3 — Graph structure and layer references.
    graph_valid = True
    total_connections = 0

    for node_id, node in index.nodes.items():
        if node["vector_id"] != node_id:
            graph_valid = False

        for layer, neighbors in node["neighbors"].items():
            if layer > node["level"]:
                graph_valid = False

            for neighbor_id in neighbors:
                total_connections += 1
                if neighbor_id not in index.nodes:
                    graph_valid = False
                elif index.nodes[neighbor_id]["level"] < layer:
                    graph_valid = False
                elif neighbor_id == node_id:
                    graph_valid = False

    print_test(
        "TEST 3: Graph structure is valid",
        graph_valid,
        f"{total_connections} directed connections",
    )
    assert graph_valid

    # TEST 4 — Euclidean distance.
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([4.0, 6.0, 3.0], dtype=np.float32)
    calculated = index._distance(a, b)
    expected = 5.0
    passed = np.isclose(calculated, expected)
    print_test(
        "TEST 4: Euclidean distance",
        passed,
        f"expected {expected}, got {calculated:.6f}",
    )
    assert passed

    # TEST 5 — Greedy search returns a node in the requested layer.
    query = data[0]
    greedy_result = index._greedy_search(query, index.entry_point, 0)
    passed = (
        greedy_result in index.nodes
        and 0 in index.nodes[greedy_result]["neighbors"]
    )
    print_test(
        "TEST 5: Greedy search returns a valid layer-0 node",
        passed,
        f"returned {greedy_result}",
    )
    assert passed

    # TEST 6 — Layer search returns valid, distance-ordered candidates.
    layer_results = index._search_layer_with_distances(
        query, [index.entry_point], ef=20, layer=0
    )
    layer_ids = [vector_id for _, vector_id in layer_results]
    layer_distances = [distance for distance, _ in layer_results]
    passed = (
        0 < len(layer_results) <= 20
        and len(layer_ids) == len(set(layer_ids))
        and all(vector_id in index.nodes for vector_id in layer_ids)
        and layer_distances == sorted(layer_distances)
    )
    print_test(
        "TEST 6: Layer search returns valid ordered candidates",
        passed,
        f"{len(layer_results)} candidates",
    )
    assert passed

    # TEST 7 — Public search returns k unique, ordered results.
    results = index.search(query, k=K, ef_search=100)
    result_ids = [item["id"] for item in results]
    result_distances = [item["distance"] for item in results]
    passed = (
        len(results) == K
        and len(result_ids) == len(set(result_ids))
        and all(vector_id in index.nodes for vector_id in result_ids)
        and result_distances == sorted(result_distances)
        and all(np.isfinite(distance) and distance >= 0
                for distance in result_distances)
    )
    print_test(
        "TEST 7: Public search returns 10 ordered results",
        passed,
        f"{len(results)} results",
    )
    assert passed

    # TEST 8 — Recall@10 for one query against exact brute-force search.
    exact_ids = set(exact_top_k(data, ids, query, K))
    approximate_ids = {item["id"] for item in index.search(
        query, k=K, ef_search=100
    )}
    single_query_recall = len(exact_ids & approximate_ids) / K
    print_test(
        "TEST 8: Single-query Recall@10",
        True,
        f"{single_query_recall:.3f}",
    )

    # TEST 8B — Observe recall as ef_search increases.
    print("\n[TEST 8B] Recall@10 at different ef_search values")
    for ef in [10, 20, 50, 100, 200, 500]:
        recall = recall_at_k(
            index, data, ids, [query], k=K, ef_search=ef
        )
        print(f"  ef_search={ef:>3}: Recall@10 = {recall:.3f}")

    # TEST 8C — Connection counts and average degree.
    layer_connection_counts = {}
    for node in index.nodes.values():
        for layer, neighbors in node["neighbors"].items():
            layer_connection_counts[layer] = (
                layer_connection_counts.get(layer, 0) + len(neighbors)
            )

    print("\n[TEST 8C] Graph connection statistics")
    print(f"  Total directed connections: {total_connections}")
    for layer in sorted(layer_connection_counts):
        count = layer_connection_counts[layer]
        print(f"  Layer {layer}: {count} connections")
    print(
        "  Average layer-0 connections per node: "
        f"{layer_connection_counts.get(0, 0) / NUM_VECTORS:.2f}"
    )

    # TEST 8D — Directed reachability from the entry point on layer 0.
    visited = {index.entry_point}
    queue = deque([index.entry_point])

    while queue:
        current_id = queue.popleft()
        for neighbor_id in index.nodes[current_id]["neighbors"].get(0, []):
            if neighbor_id not in visited:
                visited.add(neighbor_id)
                queue.append(neighbor_id)

    reachability = len(visited) / len(index.nodes)
    print(
        "\n[TEST 8D] Layer-0 reachability from entry point: "
        f"{len(visited)}/{len(index.nodes)} ({reachability:.1%})"
    )

    # TEST 8E — Degree distribution on layer 0.
    degrees = [
        len(node["neighbors"].get(0, []))
        for node in index.nodes.values()
    ]
    print("\n[TEST 8E] Layer-0 degree distribution")
    print(f"  Minimum degree: {min(degrees)}")
    print(f"  Maximum degree: {max(degrees)}")
    print(f"  Average degree: {np.mean(degrees):.2f}")
    print(f"  Nodes with zero neighbors: {sum(d == 0 for d in degrees)}")

    # TEST 8F — Recall over 100 independent noisy queries.
    # Each query is generated near a different vector from the dataset.
    query_indices = rng.choice(
        len(data), size=100, replace=False
    )
    queries = (
        data[query_indices]
        + rng.normal(
            loc=0.0,
            scale=0.05,
            size=(100, data.shape[1]),
        ).astype(np.float32)
    ).astype(np.float32)

    print("\n[TEST 8F] Recall@10 over 100 queries")
    for ef in [10, 20, 50, 100, 200, 500]:
        recall = recall_at_k(
            index, data, ids, queries, k=K, ef_search=ef
        )
        print(f"  ef_search={ef:>3}: Average Recall@10 = {recall:.3f}")

    # TEST 9 — Searching an empty index.
    empty_index = HNSWIndex()
    empty_results = empty_index.search(
        np.zeros(DIMENSION, dtype=np.float32), k=K
    )
    passed = empty_results == []
    print_test("TEST 9: Empty index search", passed)
    assert passed

    # TEST 10 — Duplicate IDs must be rejected without changing the index.
    before_count = len(index.nodes)
    duplicate_rejected = False
    try:
        index.insert(ids[0], data[0])
    except ValueError:
        duplicate_rejected = True

    passed = duplicate_rejected and len(index.nodes) == before_count
    print_test("TEST 10: Duplicate insertion is rejected", passed)
    assert passed

    # TEST 11 — Inconsistent vector dimensions must be rejected.
    dimension_rejected = False
    try:
        index.insert(
            "invalid_dimension",
            np.zeros(DIMENSION + 1, dtype=np.float32),
        )
    except ValueError:
        dimension_rejected = True

    passed = dimension_rejected and "invalid_dimension" not in index.nodes
    print_test("TEST 11: Dimension validation", passed)
    assert passed

    print("\n" + "=" * 72)
    print("ALL STRUCTURAL TESTS COMPLETED")
    print("Review the recall and graph statistics above for algorithm quality.")
    print("=" * 72)


if __name__ == "__main__":
    run_tests()
