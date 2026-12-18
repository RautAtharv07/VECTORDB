
import random
import time
import heapq

DATASET_SIZES = [1_000, 10_000, 50_000, 100_000]
K_VALUES = [5, 10, 100, 1000]


def generate_scores(size):
    return [
        (f"vec_{i}", random.random())
        for i in range(size)
    ]


def full_sort(scores, k):
    return sorted(
        scores,
        key=lambda item: item[1],
        reverse=True
    )[:k]


def min_heap_topk(scores, k):
    return heapq.nlargest(
        k,
        scores,
        key=lambda item: item[1]
    )


def benchmark(function, scores, k, iterations=10):
    # Warm-up
    function(scores, k)

    execution_times = []

    for _ in range(iterations):
        start = time.perf_counter()

        function(scores, k)

        end = time.perf_counter()

        execution_times.append(end - start)

    return sum(execution_times) / iterations


def main():
    for size in DATASET_SIZES:
        scores = generate_scores(size)

        for k in K_VALUES:
            if k > size:
                continue

            sort_time = benchmark(full_sort, scores, k)
            heap_time = benchmark(min_heap_topk, scores, k)

            sort_results = full_sort(scores, k)
            heap_results = min_heap_topk(scores, k)

            # Compare IDs and scores, ignoring result order.
            results_match = set(sort_results) == set(heap_results)

            speedup = sort_time / heap_time

            print(f"\nDataset: {size}")
            print(f"K: {k}")
            print(f"Full sorting: {sort_time * 1000:.3f} ms")
            print(f"Min heap:     {heap_time * 1000:.3f} ms")
            print(f"Speedup:      {speedup:.2f}x")
            print(f"Results match: {results_match}")


if __name__ == "__main__":
    main()
