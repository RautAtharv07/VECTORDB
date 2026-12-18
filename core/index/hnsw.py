import heapq
import random
import threading

import numpy as np


class HNSWIndex:
    def __init__(
        self,
        M=16,
        ef_construction=200,
        ef_search=50
    ):
        if M < 2:
            raise ValueError("M must be at least 2")

        if ef_construction < M:
            raise ValueError("ef_construction must be >= M")

        if ef_search < 1:
            raise ValueError("ef_search must be positive")

        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search

        # Stores node information using vector IDs as keys.
        self.nodes = {}

        # Starting node for graph traversal.
        self.entry_point = None

        # vector_id -> embedding (each value is a view into self._matrix).
        self.vector_cache = {}

        # Highest layer currently present in the graph.
        self.max_level = -1

        # Contiguous storage so distances can be computed in batches.
        self._matrix = None
        self._id_to_row = {}
        self._dimension = None

        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Storage helpers
    # ------------------------------------------------------------------
    def _append_vector(self, vector_id, embedding):
        row = len(self._id_to_row)

        if self._matrix is None:
            self._dimension = embedding.shape[0]
            self._matrix = np.empty((1024, self._dimension), dtype=np.float32)
        elif row >= self._matrix.shape[0]:
            grown = np.empty(
                (self._matrix.shape[0] * 2, self._dimension),
                dtype=np.float32
            )
            grown[:row] = self._matrix[:row]
            self._matrix = grown

            # Re-point cached views at the new buffer.
            for existing_id, existing_row in self._id_to_row.items():
                self.vector_cache[existing_id] = self._matrix[existing_row]

        self._matrix[row] = embedding
        self._id_to_row[vector_id] = row
        self.vector_cache[vector_id] = self._matrix[row]

    def _sq_distances(self, query, vector_ids):
        """Squared L2 distances from query to many stored vectors at once."""
        rows = [self._id_to_row[vector_id] for vector_id in vector_ids]
        diff = self._matrix[rows] - query
        return np.einsum("ij,ij->i", diff, diff)

    def _create_node(self, vector_id, level):
        return {
            "vector_id": vector_id,
            "level": level,
            "neighbors": {
                layer: []
                for layer in range(level + 1)
            }
        }

    def _assign_level(self):
        level = 0

        while random.random() < (1 / self.M):
            level += 1

        return level

    def _distance(self, vector_a, vector_b):
        vector_a = np.asarray(vector_a, dtype=np.float32)
        vector_b = np.asarray(vector_b, dtype=np.float32)

        if vector_a.shape != vector_b.shape:
            raise ValueError("Vector dimensions must match")

        return float(np.linalg.norm(vector_a - vector_b))

    # ------------------------------------------------------------------
    # Graph search
    # ------------------------------------------------------------------
    def _greedy_search(self, query, entry_point, layer):
        query = np.asarray(query, dtype=np.float32)

        current = entry_point
        current_distance = float(self._sq_distances(query, [current])[0])

        while True:
            neighbors = self.nodes[current]["neighbors"].get(layer)

            if not neighbors:
                break

            distances = self._sq_distances(query, neighbors)
            best = int(np.argmin(distances))

            if distances[best] < current_distance:
                current = neighbors[best]
                current_distance = float(distances[best])
            else:
                break

        return current

    def _search_layer_with_distances(self, query, entry_points, ef, layer):
        """
        Returns [(squared_distance, vector_id), ...] sorted nearest first.
        Keeping the distances avoids recomputing them later.
        """
        query = np.asarray(query, dtype=np.float32)
        entry_points = list(entry_points)

        visited = set(entry_points)
        candidates = []
        results = []

        entry_distances = self._sq_distances(query, entry_points).tolist()

        for distance, entry_point in zip(entry_distances, entry_points):
            heapq.heappush(candidates, (distance, entry_point))
            heapq.heappush(results, (-distance, entry_point))

            if len(results) > ef:
                heapq.heappop(results)

        while candidates:
            current_distance, current_id = heapq.heappop(candidates)

            # Stop when the closest unexplored candidate
            # is farther than the worst retained result.
            if len(results) >= ef and current_distance > -results[0][0]:
                break

            neighbors = [
                neighbor_id
                for neighbor_id in self.nodes[current_id]["neighbors"].get(layer, ())
                if neighbor_id not in visited
            ]

            if not neighbors:
                continue

            visited.update(neighbors)

            distances = self._sq_distances(query, neighbors).tolist()

            for neighbor_id, distance in zip(neighbors, distances):
                if len(results) < ef or distance < -results[0][0]:
                    heapq.heappush(candidates, (distance, neighbor_id))
                    heapq.heappush(results, (-distance, neighbor_id))

                    if len(results) > ef:
                        heapq.heappop(results)

        return sorted(
            (-negative_distance, vector_id)
            for negative_distance, vector_id in results
        )

    def _search_layer(self, query, entry_points, ef, layer):
        return [
            vector_id
            for _, vector_id in self._search_layer_with_distances(
                query, entry_points, ef, layer
            )
        ]

    # ------------------------------------------------------------------
    # Neighbor selection
    # ------------------------------------------------------------------
    def _select_from_sorted(self, sorted_pairs, M, keep_pruned=True):
        """
        Heuristic selection from [(squared_distance_to_query, id)] sorted
        nearest first. Pruned candidates fill leftover slots
        (keepPrunedConnections) so nodes are not left under-connected.
        """
        selected = []
        selected_rows = []
        pruned = []

        for candidate_distance, candidate_id in sorted_pairs:
            if len(selected) >= M:
                break

            if selected:
                diff = (
                    self._matrix[selected_rows]
                    - self.vector_cache[candidate_id]
                )
                to_selected = np.einsum("ij,ij->i", diff, diff)

                # Reject candidates that are too close
                # to an already selected neighbor.
                if np.any(to_selected < candidate_distance):
                    pruned.append(candidate_id)
                    continue

            selected.append(candidate_id)
            selected_rows.append(self._id_to_row[candidate_id])

        if keep_pruned:
            for candidate_id in pruned:
                if len(selected) >= M:
                    break
                selected.append(candidate_id)

        return selected

    def _select_neighbors(self, query, candidate_ids, M):
        candidate_ids = list(candidate_ids)

        if not candidate_ids:
            return []

        query = np.asarray(query, dtype=np.float32)
        distances = self._sq_distances(query, candidate_ids).tolist()

        pairs = sorted(zip(distances, candidate_ids))

        return self._select_from_sorted(pairs, M)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def insert(self, vector_id, embedding):
        embedding = np.asarray(embedding, dtype=np.float32)

        if embedding.ndim != 1 or embedding.size == 0:
            raise ValueError("Embedding must be a non-empty 1D vector")

        if not np.all(np.isfinite(embedding)):
            raise ValueError("Embedding must contain only finite values")

        with self._lock:
            if vector_id in self.nodes:
                raise ValueError(f"Vector ID already exists: {vector_id}")

            # Validate consistent dimensions.
            if self._dimension is not None and len(embedding) != self._dimension:
                raise ValueError("Embedding dimensions must match")

            self._append_vector(vector_id, embedding)

            # Assign a random level to the new node.
            level = self._assign_level()
            self.nodes[vector_id] = self._create_node(vector_id, level)

            # First node becomes the entry point.
            if self.entry_point is None:
                self.entry_point = vector_id
                self.max_level = level
                return

            current_entry = self.entry_point

            # Navigate upper layers greedily.
            for layer in range(self.max_level, level, -1):
                current_entry = self._greedy_search(
                    embedding, current_entry, layer
                )

            # Search and connect at every layer occupied by the new node.
            for layer in range(min(level, self.max_level), -1, -1):
                candidates = self._search_layer_with_distances(
                    embedding, [current_entry], self.ef_construction, layer
                )

                neighbors = self._select_from_sorted(candidates, self.M)

                self.nodes[vector_id]["neighbors"][layer] = neighbors

                max_connections = self.M * 2 if layer == 0 else self.M

                # Create reciprocal connections.
                for neighbor_id in neighbors:
                    neighbor_links = self.nodes[neighbor_id]["neighbors"][layer]
                    neighbor_links.append(vector_id)

                    # Enforce the neighbor's connection limit.
                    if len(neighbor_links) > max_connections:
                        self.nodes[neighbor_id]["neighbors"][layer] = (
                            self._select_neighbors(
                                self.vector_cache[neighbor_id],
                                neighbor_links,
                                max_connections
                            )
                        )

                if candidates:
                    current_entry = candidates[0][1]

            # Update the global entry point if necessary.
            if level > self.max_level:
                self.entry_point = vector_id
                self.max_level = level
        

    def search(self, query, k=10, ef_search=None):
        query = np.asarray(query, dtype=np.float32)

        if query.ndim != 1 or query.size == 0:
            raise ValueError("Query must be a non-empty 1D vector")

        if not np.all(np.isfinite(query)):
            raise ValueError("Query must contain only finite values")

        if k <= 0:
            raise ValueError("k must be positive")

        if ef_search is None:
            ef_search = self.ef_search

        if ef_search < k:
            raise ValueError("ef_search must be >= k")

        with self._lock:
            if not self.nodes:
                return []

            if len(query) != self._dimension:
                raise ValueError("Query dimension does not match index")

            current_entry = self.entry_point

            # Navigate from the highest layer to layer 1.
            for layer in range(self.max_level, 0, -1):
                current_entry = self._greedy_search(
                    query, current_entry, layer
                )

            # Explore multiple candidates at layer 0.
            candidates = self._search_layer_with_distances(
                query, [current_entry], ef_search, 0
            )

        # Distances were already computed during the search.
        return [
            {
                "id": vector_id,
                "distance": float(np.sqrt(squared_distance))
            }
            for squared_distance, vector_id in candidates[:k]
        ]