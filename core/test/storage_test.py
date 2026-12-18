
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import database.storage as storage


@pytest.fixture
def setup_db(tmp_path, monkeypatch):
    db_path = tmp_path / "vectors.db"
    monkeypatch.setattr(storage, "DB_PATH", str(db_path))
    storage.create_table()
    return storage


# 1. Insert a new document
def test_insert_new_vector(setup_db):
    result = setup_db.insert_vector(
        "doc1",
        [1.0, 0.0, 0.0],
        "Vector databases store embeddings.",
        {"category": "AI"}
    )
    assert result is True


# 2. Insert duplicate ID
def test_insert_duplicate_id(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0], "Original text",
        {"category": "AI"}
    )

    result = setup_db.insert_vector(
        "doc1", [0.0, 1.0, 0.0], "Different text",
        {"category": "ML"}
    )

    assert result is False


# 3. Duplicate insertion should not overwrite original data
def test_duplicate_does_not_overwrite(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0], "Original text",
        {"category": "AI"}
    )

    setup_db.insert_vector(
        "doc1", [0.0, 1.0, 0.0], "Different text",
        {"category": "ML"}
    )

    result = setup_db.get_vector("doc1")

    assert result["text"] == "Original text"
    assert np.array_equal(result["embedding"], [1.0, 0.0, 0.0])
    assert result["metadata"] == {"category": "AI"}


# 4. Retrieve stored document
def test_get_vector(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0],
        "Vector databases store embeddings.",
        {"category": "AI"}
    )

    result = setup_db.get_vector("doc1")

    assert result is not None
    assert result["text"] == "Vector databases store embeddings."
    assert np.array_equal(result["embedding"], [1.0, 0.0, 0.0])
    assert result["metadata"] == {"category": "AI"}


# 5. Update existing document
def test_update_existing_vector(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0], "Old text",
        {"category": "AI"}
    )

    result = setup_db.update_vector(
        "doc1",
        "Updated text",
        [0.0, 1.0, 0.0],
        {"category": "ML"}
    )

    assert result is True


# 6. Update nonexistent document
def test_update_nonexistent_vector(setup_db):
    result = setup_db.update_vector(
        "unknown",
        "New text",
        [0.0, 1.0, 0.0],
        {"category": "ML"}
    )

    assert result is False


# 7. Verify updated values
def test_updated_vector_values(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0], "Old text",
        {"category": "AI"}
    )

    setup_db.update_vector(
        "doc1",
        "Updated text",
        [0.0, 1.0, 0.0],
        {"category": "ML"}
    )

    result = setup_db.get_vector("doc1")

    assert result["text"] == "Updated text"
    assert np.array_equal(result["embedding"], [0.0, 1.0, 0.0])
    assert result["metadata"] == {"category": "ML"}


# 8. Delete existing document
def test_delete_existing_vector(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0], "Sample text"
    )

    assert setup_db.delete_vector("doc1") is True


# 9. Delete same document twice
def test_delete_same_vector_twice(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0], "Sample text"
    )

    assert setup_db.delete_vector("doc1") is True
    assert setup_db.delete_vector("doc1") is False


# 10. Deleted document should not be retrievable
def test_deleted_vector_not_retrievable(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0], "Sample text"
    )

    setup_db.delete_vector("doc1")

    assert setup_db.get_vector("doc1") is None


# 11. Check existing document
def test_vector_exists(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0], "Sample text"
    )

    assert setup_db.vector_exists("doc1") is True


# 12. Check nonexistent document
def test_vector_does_not_exist(setup_db):
    assert setup_db.vector_exists("unknown") is False


# 13. Filter documents by metadata
def test_metadata_filter_matching_records(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0], "AI text",
        {"category": "AI"}
    )
    setup_db.insert_vector(
        "doc2", [0.0, 1.0, 0.0], "ML text",
        {"category": "ML"}
    )
    setup_db.insert_vector(
        "doc3", [0.0, 0.0, 1.0], "Another AI text",
        {"category": "AI"}
    )

    results = setup_db.filter_vectors_by_metadata(
        {"category": "AI"}
    )

    assert len(results) == 2
    assert all(item["metadata"]["category"] == "AI" for item in results)


# 14. Metadata filter with no matches
def test_metadata_filter_no_match(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0], "AI text",
        {"category": "AI"}
    )

    results = setup_db.filter_vectors_by_metadata(
        {"category": "Unknown"}
    )

    assert results == []


# 15. Filter using multiple metadata conditions
def test_metadata_filter_multiple_conditions(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0], "AI text",
        {"category": "AI", "language": "Python"}
    )
    setup_db.insert_vector(
        "doc2", [0.0, 1.0, 0.0], "ML text",
        {"category": "AI", "language": "Java"}
    )

    results = setup_db.filter_vectors_by_metadata(
        {"category": "AI", "language": "Python"}
    )

    assert len(results) == 1
    assert results[0]["id"] == "doc1"


# 16. Insert vector without text
def test_insert_vector_without_text(setup_db):
    result = setup_db.insert_vector(
        "doc1",
        [1.0, 0.0, 0.0]
    )

    assert result is True


# 17. Retrieve vector without text
def test_get_vector_without_text(setup_db):
    setup_db.insert_vector(
        "doc1",
        [1.0, 0.0, 0.0]
    )

    result = setup_db.get_vector("doc1")

    assert result is not None
    assert result["text"] is None


# 18. Retrieve all vectors
def test_get_all_vectors(setup_db):
    setup_db.insert_vector(
        "doc1", [1.0, 0.0, 0.0], "AI text"
    )

    setup_db.insert_vector(
        "doc2", [0.0, 1.0, 0.0]
    )

    results = setup_db.get_all_vectors()

    assert len(results) == 2

    vectors = {item["id"]: item for item in results}

    assert vectors["doc1"]["text"] == "AI text"
    assert vectors["doc2"]["text"] is None


# 19. Verify text column is nullable
def test_text_column_is_nullable(setup_db):
    conn = setup_db.get_connection()

    try:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(vectors)")
        columns = cursor.fetchall()

        text_column = next(
            col for col in columns if col[1] == "text"
        )

        assert text_column[3] == 0

    finally:
        conn.close()


# 20. Verify migration from an older database
def test_migrate_old_database(setup_db):
    conn = setup_db.get_connection()

    try:
        conn.execute("DROP TABLE vectors")

        conn.execute("""
            CREATE TABLE vectors (
                id TEXT PRIMARY KEY,
                embedding BLOB NOT NULL,
                metadata TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()

    finally:
        conn.close()

    setup_db.create_table()

    result = setup_db.insert_vector(
        "doc1",
        [1.0, 0.0, 0.0]
    )

    assert result is True

    vector = setup_db.get_vector("doc1")
    assert vector["text"] is None
