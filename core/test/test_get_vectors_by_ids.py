import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from database.storage import (
    get_vectors_by_ids,
    get_vector,
)
import numpy as np

# Test 1: Fetch 3 existing vector IDs
def test_three_existing_vectors():

    # First, get 3 existing records from the database
    all_ids = [
        "vec_1",
        "vec_2",
        "vec_3"
    ]

    # Fetch vectors using their IDs
    result = get_vectors_by_ids(all_ids)

    # Confirm that 3 records are returned
    assert len(result) == 3

    # Confirm that all requested IDs exist in results
    returned_ids = {vector["id"] for vector in result}

    assert returned_ids == set(all_ids)

    # Confirm that each record has the expected fields
    for vector in result:
        assert "id" in vector
        assert "text" in vector
        assert "embedding" in vector
        assert "metadata" in vector

        # Compare with individual database lookup
        expected = get_vector(vector["id"])

        assert vector["text"] == expected["text"]
        assert np.array_equal(
    vector["embedding"],
    expected["embedding"]
)
        assert vector["metadata"] == expected["metadata"]

    print("Test 1 passed: Three existing vectors returned correctly.")


# Test 2: Empty list
def test_empty_vector_ids():

    result = get_vectors_by_ids([])

    assert result == []

    print("Test 2 passed: Empty list returns an empty list.")


if __name__ == "__main__":
    test_three_existing_vectors()
    test_empty_vector_ids()

    print("\nAll tests passed!")
