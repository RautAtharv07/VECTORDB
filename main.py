import os

from database.storage import create_table, get_all_vectors
from core.vector import brute_force_search
from core.index.ivf import IVFIndex

INDEX_PATH = "data/ivf_index.json"

create_table()

stored_vectors = get_all_vectors()
query = stored_vectors[0]["embedding"]

if os.path.exists(INDEX_PATH):
    print("Loading existing IVF index...")
    ivf = IVFIndex.load(INDEX_PATH)

else:
    print("Training new IVF index...")
    ivf = IVFIndex(nlist=10, nprobe=3)
    ivf.train()
    ivf.build()
    ivf.save(INDEX_PATH)

results = ivf.search(query, k=5)

print("\n========== IVF SEARCH RESULTS ==========")

for result in results:
    print(result["id"], result["similarity"])