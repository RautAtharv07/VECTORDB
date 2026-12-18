
import sqlite3
import time
import statistics
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.vector import deserialize_vector

BASE_DIR = Path(__file__).resolve().parents[1]

DB_PATH = BASE_DIR / "benchmark" / "data" / "retrieval_benchmark.db"

SIZES = [1000, 10000, 50000, 100000]
RUNS = 5


def benchmark(size):
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}\n"
            "Run your database preparation script first."
        )

    connection = sqlite3.connect(DB_PATH)

    query_times = []
    deserialization_times = []
    total_times = []

    try:
        for _ in range(RUNS):

            start = time.perf_counter()

            rows = connection.execute(
                "SELECT embedding FROM vectors LIMIT ?", (size,)
            ).fetchall()

            query_time = time.perf_counter() - start

            start = time.perf_counter()

            vectors = [deserialize_vector(row[0]) for row in rows]

            deserialization_time = time.perf_counter() - start

            query_times.append(query_time)
            deserialization_times.append(deserialization_time)
            total_times.append(query_time + deserialization_time)

    finally:
        connection.close()

    return (
        statistics.mean(query_times),
        statistics.mean(deserialization_times),
        statistics.mean(total_times),
        len(rows)
    )


if __name__ == "__main__":

    print("Vectors | Query (ms) | Deserialize (ms) | Total (ms)")

    for size in SIZES:

        query, deserialize, total, count = benchmark(size)

        print(
            f"{count:7} | "
            f"{query * 1000:10.3f} | "
            f"{deserialize * 1000:16.3f} | "
            f"{total * 1000:10.3f}"
        )
