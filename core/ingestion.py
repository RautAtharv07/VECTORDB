
from core.embedding import embed_text
from database.storage import insert_vector


def ingest_text(vector_id, text, metadata=None):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text must be a non-empty string")

    if not isinstance(vector_id, str) or not vector_id.strip():
        raise ValueError("Invalid vector ID")

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text cannot be empty or invalid")

    embedding = embed_text(text)

    return insert_vector(
        vector_id=vector_id,
        embedding=embedding,
        metadata=metadata,
        text=text
    )
