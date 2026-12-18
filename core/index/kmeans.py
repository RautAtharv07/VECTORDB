import numpy as np

def initialize_centroids(vectors, k):
    """
    Randomly selects k unique vectors from the dataset as initial centroids.
    """
    if len(vectors) == 0:
        raise ValueError("Vectors cannot be empty")

    if k <= 0 or k > len(vectors):
        raise ValueError("k must be between 1 and the number of vectors")
    
    if len(vectors) < k:
        raise ValueError("Number of clusters (k) cannot exceed number of vectors.")
    
    indices = np.random.choice(len(vectors), size=k, replace=False)

    return vectors[indices].copy()


def assign_clusters(vectors, centroids):
    """
    Assign each vector to its nearest centroid.
    Returns an array containing cluster IDs.
    """
    distances = np.linalg.norm(
        vectors[:, np.newaxis, :] - centroids[np.newaxis, :, :],
        axis=2
    )

    assignments = np.argmin(distances, axis=1)

    return assignments



def update_centroids(vectors, assignments, k):
    """
    Recalculate centroids using the mean of assigned vectors.
    """
    dimensions = vectors.shape[1]

    new_centroids = np.zeros(
        (k, dimensions),
        dtype=np.float32
    )

    for cluster_id in range(k):
        cluster_vectors = vectors[assignments == cluster_id]

        if len(cluster_vectors) > 0:
            new_centroids[cluster_id] = np.mean(
                cluster_vectors,
                axis=0
            )
        else:
            # Reinitialize empty cluster using a random vector.
            random_index = np.random.randint(len(vectors))
            new_centroids[cluster_id] = vectors[random_index]

    return new_centroids


def initialize_centroids_kmeans_plus_plus(vectors, k):
    if len(vectors) == 0:
        raise ValueError("Vectors cannot be empty")

    if k <= 0 or k > len(vectors):
        raise ValueError("Invalid number of clusters")

    n = len(vectors)

    centroids = []

    # Select the first centroid randomly.
    first_index = np.random.randint(n)
    centroids.append(vectors[first_index])

    for _ in range(1, k):

        # Calculate squared distances to existing centroids.
        distances = np.linalg.norm(
            vectors[:, np.newaxis, :] -
            np.array(centroids)[np.newaxis, :, :],
            axis=2
        ) ** 2

        # Find each vector's distance to its nearest centroid.
        min_distances = np.min(distances, axis=1)

        # Calculate selection probabilities.
        probabilities = min_distances / np.sum(min_distances)

        # Select the next centroid.
        next_index = np.random.choice(
            n,
            p=probabilities
        )

        centroids.append(vectors[next_index])

    return np.array(centroids, dtype=np.float32)

def calculate_inertia(vectors, centroids, assignments):
    total = 0.0

    for i, vector in enumerate(vectors):
        centroid = centroids[assignments[i]]
        distance = np.linalg.norm(vector - centroid)
        total += distance ** 2

    return total

def kmeans(vectors, k, max_iterations=100, tolerance=1e-4):
    centroids = initialize_centroids_kmeans_plus_plus(vectors, k)

    for iteration in range(max_iterations):
        assignments = assign_clusters(vectors, centroids)

        new_centroids = update_centroids(
            vectors,
            assignments,
            k
        )

        movement = np.linalg.norm(
            new_centroids - centroids
        )

        centroids = new_centroids

        if movement < tolerance:
            print(f"Converged after {iteration + 1} iterations")
            break

    # Ensure assignments correspond to the final centroids.
    assignments = assign_clusters(vectors, centroids)

    return centroids, assignments
"""

vectors = np.random.rand(1000, 384).astype(np.float32)

centroids, assignments = kmeans(
    vectors,
    k=10
)

cluster_counts = np.bincount(assignments, minlength=10)

print("Cluster sizes:", cluster_counts)
print("Total assigned:", cluster_counts.sum())
print("Empty clusters:", np.sum(cluster_counts == 0))
inertia = calculate_inertia(vectors, centroids, assignments)

print("Inertia:", inertia)"""