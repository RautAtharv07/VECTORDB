import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from database.storage import (
    set_database_path,
    create_table,
    insert_vector,
)

DB_PATH = "data/vectors_10k.db"
TOTAL_VECTORS = 10_000
DIMENSION = 384
BATCH_SIZE = 500

def generate_dataset():
    set_database_path(DB_PATH)
    create_table()

    rng = np.random.default_rng(42)

    for start in range(0, TOTAL_VECTORS, BATCH_SIZE):
        end = min(start + BATCH_SIZE, TOTAL_VECTORS)

        vectors = rng.normal(
            size=(end - start, DIMENSION)
        ).astype(np.float32)

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors /= norms

        for i, vector in enumerate(vectors, start=start):
            success = insert_vector(
                vector_id=f"vec_{i}",
                embedding=vector.tolist(),
                text=f"Sample vector {i}",
                metadata={"source": "synthetic"}
            )

            if not success:
                raise RuntimeError(f"Failed to insert vec_{i}")

        print(f"Inserted {end}/{TOTAL_VECTORS} vectors")

    print("Dataset generation completed.")


if __name__ == "__main__":
    generate_dataset()
