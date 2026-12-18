
from sentence_transformers import SentenceTransformer

# Load the model once
model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text must be a non-empty string")

    embedding = model.encode(text)

    return embedding


def embed_texts(texts):
    if not texts:
        raise ValueError("Texts list must not be empty")

    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("Every item must be a non-empty string")

    embeddings = model.encode(texts)

    return embeddings
