
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import database.storage as storage

from core.vector import search_text
from core.embedding import embed_text


# --------------------------------------------------
# Database fixture
# --------------------------------------------------

@pytest.fixture
def setup_db(tmp_path, monkeypatch):

    db_path = tmp_path / "vectors.db"

    monkeypatch.setattr(
        storage,
        "DB_PATH",
        str(db_path)
    )

    storage.create_table()

    return storage


# --------------------------------------------------
# 1. Test text retrieval using semantic search
# --------------------------------------------------

def test_text_retrieval(setup_db):

    text1 = "Vector databases store numerical embeddings."
    text2 = "Python is a programming language."

    setup_db.insert_vector(
        "doc1",
        embed_text(text1),
        text1,
        {"category": "AI"}
    )

    setup_db.insert_vector(
        "doc2",
        embed_text(text2),
        text2,
        {"category": "Programming"}
    )

    results = search_text(
        "How do vector databases store information?",
        k=2
    )

    assert len(results) == 2
    assert results[0]["text"] is not None
    assert "similarity" in results[0]


# --------------------------------------------------
# 2. Test retrieval of original text
# --------------------------------------------------

def test_retrieve_original_text(setup_db):

    text = "Vector databases store numerical embeddings."

    setup_db.insert_vector(
        "doc1",
        embed_text(text),
        text,
        {"category": "AI"}
    )

    document = setup_db.get_vector("doc1")

    assert document is not None

    assert document["text"] == text

    assert document["metadata"] == {"category": "AI"}


# --------------------------------------------------
# 3. Test metadata filtering
# --------------------------------------------------

def test_metadata_filter(setup_db):

    text1 = "Vector databases store embeddings."
    text2 = "Python is a programming language."

    setup_db.insert_vector(
        "doc1",
        embed_text(text1),
        text1,
        {"category": "AI"}
    )

    setup_db.insert_vector(
        "doc2",
        embed_text(text2),
        text2,
        {"category": "Programming"}
    )

    results = setup_db.filter_vectors_by_metadata(
        {"category": "AI"}
    )

    assert len(results) == 1

    assert results[0]["id"] == "doc1"
