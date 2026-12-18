
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.ingestion import ingest_text
import database.storage as storage


@pytest.fixture
def setup_db(tmp_path, monkeypatch):
    db_path = tmp_path / "vectors.db"

    monkeypatch.setattr(storage, "DB_PATH", str(db_path))
    storage.create_table()

    return storage


# 1. Valid text gets stored with its embedding
def test_valid_text_ingestion(setup_db):
    result = ingest_text(
        vector_id="doc1",
        text="Vector databases store embeddings."
    )

    assert result is True

    stored = setup_db.get_vector("doc1")

    assert stored is not None
    assert stored["embedding"] is not None
    assert stored["embedding"].shape == (384,)


# 2. Original text is preserved exactly
def test_original_text_preserved(setup_db):
    original_text = "  Vector databases store embeddings.  "

    ingest_text(
        vector_id="doc1",
        text=original_text
    )

    stored = setup_db.get_vector("doc1")

    assert stored["text"] == original_text


# 3. Metadata is preserved
def test_metadata_preserved(setup_db):
    metadata = {
        "category": "AI",
        "source": "documentation"
    }

    ingest_text(
        vector_id="doc1",
        text="Machine learning documentation.",
        metadata=metadata
    )

    stored = setup_db.get_vector("doc1")

    assert stored["metadata"] == metadata


# 4. Duplicate IDs are handled correctly
def test_duplicate_ids(setup_db):
    ingest_text(
        vector_id="doc1",
        text="Original text"
    )

    result = ingest_text(
        vector_id="doc1",
        text="Different text"
    )

    assert result is False

    stored = setup_db.get_vector("doc1")

    assert stored["text"] == "Original text"


# 5. Empty text raises ValueError
def test_empty_text(setup_db):
    with pytest.raises(ValueError):
        ingest_text(
            vector_id="doc1",
            text=""
        )


# 6. Invalid input raises ValueError
@pytest.mark.parametrize("invalid_text", [
    None,
    123,
    [],
    {},
])
def test_invalid_text_raises_value_error(setup_db, invalid_text):
    with pytest.raises(ValueError):
        ingest_text(
            vector_id="doc1",
            text=invalid_text
        )


# 7. Invalid vector ID raises ValueError
@pytest.mark.parametrize("invalid_id", [
    None,
    "",
    123,
])
def test_invalid_vector_id_raises_value_error(setup_db, invalid_id):
    with pytest.raises(ValueError):
        ingest_text(
            vector_id=invalid_id,
            text="Valid text"
        )
