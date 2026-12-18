
import json
import sqlite3
from pathlib import Path
from core.vector import serialize_vector, deserialize_vector

DB_PATH = "data/vectors.db"

def set_database_path(path):
    global DB_PATH

    DB_PATH = str(path)
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)

def get_connection():
    return sqlite3.connect(DB_PATH)


def create_table():
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS vectors (
                id TEXT PRIMARY KEY,
                text TEXT ,
                embedding BLOB NOT NULL,
                metadata TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Migration: add text column if an older database lacks it
        cursor.execute("PRAGMA table_info(vectors)")
        columns = [row[1] for row in cursor.fetchall()]

        if "text" not in columns:
            cursor.execute("ALTER TABLE vectors ADD COLUMN text TEXT")

        conn.commit()

    finally:
        conn.close()


def insert_vector(vector_id, embedding, text=None, metadata=None):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        embedding_blob = serialize_vector(embedding)
        metadata_json = json.dumps(metadata or {})

        cursor.execute("""
            INSERT INTO vectors (id, text, embedding, metadata)
            VALUES (?, ?, ?, ?)
        """, (vector_id, text, embedding_blob, metadata_json))

        conn.commit()
        return True

    except sqlite3.IntegrityError:
        return False

    finally:
        conn.close()


def get_vector(vector_id):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT id, text, embedding, metadata
            FROM vectors
            WHERE id = ?
        """, (vector_id,))

        result = cursor.fetchone()

        if result is None:
            return None

        vector_id, text, embedding_blob, metadata_json = result

        return {
            "id": vector_id,
            "text": text,
            "embedding": deserialize_vector(embedding_blob),
            "metadata": json.loads(metadata_json or "{}")
        }

    finally:
        conn.close()


def get_all_vectors():
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT id, text, embedding, metadata
            FROM vectors
        """)

        rows = cursor.fetchall()

        vectors = []

        for vector_id, text, embedding_blob, metadata_json in rows:
            vectors.append({
                "id": vector_id,
                "text": text,
                "embedding": deserialize_vector(embedding_blob),
                "metadata": json.loads(metadata_json or "{}")
            })

        return vectors

    finally:
        conn.close()


def update_vector(vector_id, text, embedding, metadata=None):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        embedding_blob = serialize_vector(embedding)
        metadata_json = json.dumps(metadata or {})

        cursor.execute("""
            UPDATE vectors
            SET text = ?, embedding = ?, metadata = ?
            WHERE id = ?
        """, (text, embedding_blob, metadata_json, vector_id))

        conn.commit()

        return cursor.rowcount > 0

    finally:
        conn.close()
        


def delete_vector(vector_id):
    if not isinstance(vector_id, str) or not vector_id.strip():
        raise ValueError("Invalid vector ID")

    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            DELETE FROM vectors
            WHERE id = ?
        """, (vector_id,))

        conn.commit()

        return cursor.rowcount > 0

    finally:
        conn.close()


def vector_exists(vector_id):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT 1
            FROM vectors
            WHERE id = ?
        """, (vector_id,))

        return cursor.fetchone() is not None

    finally:
        conn.close()


def filter_vectors_by_metadata(filters):
    vectors = get_all_vectors()

    results = []

    for vector in vectors:
        metadata = vector["metadata"]

        if all(
            metadata.get(key) == value
            for key, value in filters.items()
        ):
            results.append(vector)

    return results

""""One limitation: SQLite has a limit on the number of SQL parameters. 
We'll address batching for large candidate sets later."""
def get_vectors_by_ids(vector_ids):
    if not vector_ids:
        return []

    conn = get_connection()

    try:
        cursor = conn.cursor()

        placeholders = ",".join("?" for _ in vector_ids)

        cursor.execute(f"""
            SELECT id, text, embedding, metadata
            FROM vectors
            WHERE id IN ({placeholders})
        """, tuple(vector_ids))

        rows = cursor.fetchall()

        vectors = []

        for vector_id, text, embedding_blob, metadata_json in rows:
            vectors.append({
                "id": vector_id,
                "text": text,
                "embedding": deserialize_vector(embedding_blob),
                "metadata": json.loads(metadata_json or "{}")
            })

        return vectors

    finally:
        conn.close()

