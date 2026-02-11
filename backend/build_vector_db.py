import pickle
import faiss
import os
from sentence_transformers import SentenceTransformer
from load_pdf import load_pdfs

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

VECTOR_PATH = os.path.join(BASE_DIR, "vector.index")
DOC_PATH = os.path.join(BASE_DIR, "documents.pkl")

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

documents = load_pdfs()
texts = [d["text"] for d in documents]

embeddings = model.encode(texts, show_progress_bar=True)

dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)

faiss.write_index(index, VECTOR_PATH)

with open(DOC_PATH, "wb") as f:
    pickle.dump(documents, f)

print("✅ Vector DB đã tạo xong")
print(f"Số vector: {len(documents)}")
