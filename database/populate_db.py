import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from database.storage import insert_vector, get_all_vectors

inserted = 0
failed = 0

for i in range(1000):
    embedding = np.random.rand(384).astype(np.float32)

    result = insert_vector(
        vector_id=f"vec_{i}",
        embedding=embedding,
        text=f"Sample vector {i}",
        metadata={"source": "test"}
    )

    if result:
        inserted += 1
    else:
        failed += 1

print("Successfully inserted:", inserted)
print("Failed insertions:", failed)
print("Total vectors in database:", len(get_all_vectors()))