import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from database.storage import get_all_vectors,get_vectors_by_ids
from core.index.kmeans import kmeans
import json


class IVFIndex:

    def __init__(self, nlist, nprobe):
        self.nlist = nlist
        self.nprobe = nprobe
        self.vector_ids = None
        self.centroids = None
        self.inverted_lists = {}
        self.assignments = None
        self.is_trained = False

    
    def build(self):
        if not self.is_trained:
            raise ValueError("IVF index must be trained before building")

        self.inverted_lists = {
            cluster_id: []
            for cluster_id in range(self.nlist)
        }

        for vector_id, cluster_id in zip(
            self.vector_ids,
            self.assignments
        ):
            self.inverted_lists[int(cluster_id)].append(vector_id)
        self.indexed_vector_count = len(self.vector_ids)

        return self.inverted_lists


    
    def train(self):
        vectors = get_all_vectors()

        if not vectors:
            raise ValueError("Cannot train IVF index without vectors")

        embeddings = np.array(
            [vector["embedding"] for vector in vectors],
            dtype=np.float32
        )

        if self.nlist > len(embeddings):
            raise ValueError("nlist cannot exceed the number of vectors")

        self.centroids, self.assignments = kmeans(
            embeddings,
            self.nlist
        )

        self.vector_ids = [vector["id"] for vector in vectors]
        self.is_trained = True
    
  

    
    
    def search(self, query_vector, k=5):

        # 1. Validate index
        if not self.is_trained:
            raise ValueError("Index must be trained before searching.")

        if not self.inverted_lists:
            raise ValueError("Index must be built before searching.")

        # 2. Validate query
        query_vector = np.asarray(query_vector, dtype=np.float32)

        if query_vector.ndim != 1:
            raise ValueError("Query vector must be 1-dimensional.")

        if query_vector.shape[0] != self.centroids.shape[1]:
            raise ValueError("Query vector dimension mismatch.")

        if not np.all(np.isfinite(query_vector)):
            raise ValueError("Query vector contains invalid values.")

        if np.linalg.norm(query_vector) == 0:
            raise ValueError("Query vector cannot be a zero vector.")

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer.")

        if not isinstance(self.nprobe, int) or isinstance(self.nprobe, bool):
            raise ValueError("nprobe must be an integer.")

        if not 1 <= self.nprobe <= self.nlist:
            raise ValueError("nprobe must be between 1 and nlist.")

        # 3. Calculate Euclidean distance to centroids
        centroid_distances = np.linalg.norm(
            self.centroids - query_vector,
            axis=1
        )

        # 4. Select nearest clusters
        nearest_clusters = np.argsort(centroid_distances)[:self.nprobe]

        # 5. Collect candidate vector IDs
        candidate_ids = []

        for cluster_id in nearest_clusters:
            candidate_ids.extend(
                self.inverted_lists[int(cluster_id)]
            )

        # 6. Fetch only candidate vectors from SQLite
        candidate_vectors = get_vectors_by_ids(candidate_ids)

        # 7. Calculate cosine similarity
        query_norm = np.linalg.norm(query_vector)

        candidates = []

        for vector in candidate_vectors:

            embedding = np.asarray(
                vector["embedding"],
                dtype=np.float32
            )

            vector_norm = np.linalg.norm(embedding)

            if vector_norm == 0:
                continue

            similarity = np.dot(
                query_vector,
                embedding
            ) / (query_norm * vector_norm)

            candidates.append({
                "id": vector["id"],
                "text": vector["text"],
                "similarity": float(similarity),
                "metadata": vector["metadata"]
            })

        # 8. Return top-k results
        candidates.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        return candidates[:k]
    
    def to_dict(self):

        if not self.is_trained or not self.inverted_lists:
            raise ValueError("Cannot serialize an unbuilt IVF index")

        return {
            "version": 1,
            "nlist": self.nlist,
            "nprobe": self.nprobe,
            "dimension": self.centroids.shape[1],
            "metric": "euclidean",
            "centroids": self.centroids.tolist(),
            "inverted_lists": self.inverted_lists,
            "is_trained": self.is_trained,
            "indexed_vector_count": self.indexed_vector_count
        }

    @classmethod
    def from_dict(cls, data):

        # 1. Validate version
        if data["version"] != 1:
            raise ValueError("Unsupported index version")

        # 2. Initialize IVF index
        index = cls(
            nlist=data["nlist"],
            nprobe=data["nprobe"]
        )

        # 3. Restore centroids
        index.centroids = np.asarray(
            data["centroids"],
            dtype=np.float32
        )

        # 4. Restore inverted lists
        index.inverted_lists = {
            int(cluster_id): vector_ids
            for cluster_id, vector_ids in data["inverted_lists"].items()
        }

        # 5. Restore metadata BEFORE validation
        index.is_trained = data["is_trained"]
        index.indexed_vector_count = data["indexed_vector_count"]

        # 6. Validate centroid dimensions
        if index.centroids.shape != (
            index.nlist,
            data["dimension"]
        ):
            raise ValueError("Invalid centroid dimensions")

        # 7. Validate inverted lists
        if set(index.inverted_lists.keys()) != set(range(index.nlist)):
            raise ValueError("Invalid inverted list structure")

        # 8. Validate indexed vector count
        total_indexed = sum(
            len(ids) for ids in index.inverted_lists.values()
        )

        if total_indexed != index.indexed_vector_count:
            raise ValueError("Index vector count mismatch")

        # 9. Validate training status
        if not index.is_trained:
            raise ValueError("Loaded index is not trained")

        # 10. Validate nprobe
        if not 1 <= index.nprobe <= index.nlist:
            raise ValueError("Invalid nprobe value")

        return index

    
    def save(self, file_path):
        index_data = self.to_dict()

        with open(file_path, "w") as file:
            json.dump(index_data, file)
    
    @classmethod
    def load(cls, file_path):
        with open(file_path, "r") as file:
            index_data = json.load(file)

        return cls.from_dict(index_data)
        
        

"""from database.storage import DB_PATH, get_all_vectors

print("Database path:", DB_PATH)
print("Vectors in database:", len(get_all_vectors()))"""

"""# Create IVF index
ivf = IVFIndex(nlist=10, nprobe=3)

# Train using existing SQLite vectors
ivf.train()

# Display results
print("Training successful!")
print("Number of centroids:", len(ivf.centroids))
print("Centroid shape:", ivf.centroids.shape)
print("Index trained:", ivf.is_trained)

ivf.build()

print("Number of inverted lists:", len(ivf.inverted_lists))

total_vectors = sum(
    len(ids) for ids in ivf.inverted_lists.values()
)

print("Total vectors indexed:", total_vectors)

for cluster_id, vector_ids in ivf.inverted_lists.items():
    print(f"Cluster {cluster_id}: {len(vector_ids)} vectors")"""

"""ivf = IVFIndex(nlist=10, nprobe=3)

ivf.train()

ivf.build()
# Run IVF search
query_vector = np.asarray(
    get_all_vectors()[0]["embedding"],
    dtype=np.float32
)

k = 5

results = ivf.search(
    query_vector=query_vector,
    k=k
)

# Calculate number of candidate vectors retrieved
nearest_clusters = np.argsort(
    np.linalg.norm(ivf.centroids - query_vector, axis=1)
)[:ivf.nprobe]

candidate_ids = []

for cluster_id in nearest_clusters:
    candidate_ids.extend(
        ivf.inverted_lists[int(cluster_id)]
    )

# Display results
print("\n========== IVF SEARCH RESULTS ==========")

print("nlist:", ivf.nlist)
print("nprobe:", ivf.nprobe)
print("k:", k)

print("\nNearest clusters:", nearest_clusters)
print("Candidate vectors retrieved:", len(candidate_ids))

print("\nTop 5 Results:")

for i, result in enumerate(results, start=1):
    print(f"\nResult {i}")
    print("ID:", result["id"])
    print("Text:", result["text"])
    print("Similarity:", result["similarity"])
    print("Metadata:", result["metadata"])

print("\n========================================")"""
"""ivf = IVFIndex(nlist=10, nprobe=3)

# Train using existing SQLite vectors
ivf.train()
ivf.build()
"""
"""
index_data = ivf.to_dict()
print(index_data.keys())
print(index_data["dimension"])
print(index_data["nlist"])
print(sum(len(ids) for ids in index_data["inverted_lists"].values()))"""
"""index_data = ivf.to_dict()
loaded_index = IVFIndex.from_dict(index_data)

print(loaded_index.nlist)
print(loaded_index.nprobe)
print(loaded_index.centroids.shape)
print(sum(len(ids) for ids in loaded_index.inverted_lists.values()))
query = get_all_vectors()[0]["embedding"]

original_results = ivf.search(query, k=5)
loaded_results = loaded_index.search(query, k=5)

print("Original:", [r["id"] for r in original_results])
print("Loaded:", [r["id"] for r in loaded_results])"""