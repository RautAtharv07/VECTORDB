
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.embedding import embed_text, embed_texts
def test_embed_text():
    embedding = embed_text("Vector databases store embeddings.")

    assert embedding.shape == (384,)


def test_embed_texts():
    texts = [
        "Vector databases store embeddings.",
        "Machine learning uses numerical representations."
    ]

    embeddings = embed_texts(texts)

    assert embeddings.shape == (2, 384)


def test_empty_text():
    import pytest

    with pytest.raises(ValueError):
        embed_text("")


def test_empty_texts():
    import pytest

    with pytest.raises(ValueError):
        embed_texts([])
