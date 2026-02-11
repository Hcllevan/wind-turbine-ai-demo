from sentence_transformers import SentenceTransformer
import numpy as np
import os
import pickle

# =========================
# CONFIG
# =========================
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
VECTOR_DB_PATH = "backend/vector_db.pkl"

# =========================
# LOAD MODEL
# =========================
_embedder = SentenceTransformer(EMBEDDING_MODEL)

# =========================
# LOAD VECTOR DB
# =========================
if os.path.exists(VECTOR_DB_PATH):
    with open(VECTOR_DB_PATH, "rb") as f:
        VECTOR_DB = pickle.load(f)
else:
    VECTOR_DB = []  # mỗi phần tử: {text, embedding, metadata}


# =========================
# UTILS
# =========================
def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# =========================
# MAIN SEARCH FUNCTION
# =========================
def search_documents(
    query: str,
    xr_layer: str = "Overview",
    xr_component: str = "General",
    top_k: int = 5,
):
    """
    Search documents with XR metadata filtering
    """
    if not VECTOR_DB:
        return []

    query_embedding = _embedder.encode(query)

    scored_docs = []

    for doc in VECTOR_DB:
        score = cosine_similarity(query_embedding, doc["embedding"])

        meta = doc.get("metadata", {})

        # XR filter (an toàn – không có metadata cũng không crash)
        if xr_layer and meta.get("xr_layer") not in (None, xr_layer):
            continue
        if xr_component and meta.get("xr_component") not in (None, xr_component):
            continue

        scored_docs.append((score, doc))

    scored_docs.sort(key=lambda x: x[0], reverse=True)

    results = []
    for score, doc in scored_docs[:top_k]:
        results.append(doc)

    return results
