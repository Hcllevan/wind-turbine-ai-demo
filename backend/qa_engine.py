import os
import pickle
from typing import List, Dict

from openai import OpenAI
from sentence_transformers import SentenceTransformer
import faiss
import PyPDF2

# =========================
# CONFIG
# =========================
OPENAI_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
VECTOR_STORE_PATH = "backend/vector_store.pkl"

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# =========================
# LOAD & PARSE DATA
# =========================
def load_pdf_chunks(pdf_path: str) -> List[Dict]:
    reader = PyPDF2.PdfReader(pdf_path)
    full_text = "\n".join(page.extract_text() for page in reader.pages)

    chunks = []
    blocks = full_text.split("--------------------------------------------------------------------------------")

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        meta = {}
        lines = block.splitlines()
        content_lines = []

        for line in lines:
            if ":" in line and line.split(":")[0].lower() in [
                "id", "layer", "component", "topic", "content", "key relations", "typical questions"
            ]:
                key, value = line.split(":", 1)
                meta[key.strip().lower()] = value.strip()
            else:
                content_lines.append(line)

        chunks.append({
            "id": meta.get("id", ""),
            "layer": meta.get("layer", "Overview"),
            "component": meta.get("component", ""),
            "topic": meta.get("topic", ""),
            "content": meta.get("content", "\n".join(content_lines)),
            "key_relations": meta.get("key relations", "")
        })

    return chunks


# =========================
# VECTOR STORE
# =========================
def build_vector_store(chunks: List[Dict]):
    model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [
        c["content"] + "\n" + c.get("key_relations", "")
        for c in chunks
    ]

    embeddings = model.encode(texts, show_progress_bar=True)
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    with open(VECTOR_STORE_PATH, "wb") as f:
        pickle.dump((index, chunks), f)


def load_vector_store():
    with open(VECTOR_STORE_PATH, "rb") as f:
        return pickle.load(f)


# =========================
# OPENAI CALL
# =========================
def call_openai(context: str, question: str) -> str:
    system_prompt = (
        "Bạn là giảng viên và kỹ sư điện gió.\n"
        "Chỉ sử dụng thông tin trong CONTEXT.\n"
        "KHÔNG liệt kê tài liệu, KHÔNG trích dẫn nguyên văn.\n"
        "Giải thích lại bằng tiếng Việt kỹ thuật, rõ ràng, mạch lạc.\n"
        "Nếu CONTEXT không đủ, hãy nói rõ là tài liệu chưa đủ."
    )

    user_prompt = f"""
CONTEXT:
{context}

CÂU HỎI:
{question}

TRẢ LỜI:
"""

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content.strip()


# =========================
# MAIN QA FUNCTION
# =========================
def answer_question(question: str, layer: str, top_k: int = 3):
    index, chunks = load_vector_store()
    model = SentenceTransformer(EMBEDDING_MODEL)

    # filter by layer FIRST
    filtered = [c for c in chunks if c["layer"].lower() == layer.lower()]

    if not filtered:
        return "Không có dữ liệu phù hợp với context này.", []

    texts = [
        c["content"] + "\n" + c.get("key_relations", "")
        for c in filtered
    ]

    embeddings = model.encode(texts)
    dim = embeddings.shape[1]

    temp_index = faiss.IndexFlatL2(dim)
    temp_index.add(embeddings)

    q_emb = model.encode([question])
    _, indices = temp_index.search(q_emb, top_k)

    selected = [filtered[i] for i in indices[0]]

    context_text = "\n\n".join(
        c["content"] + "\n" + c.get("key_relations", "")
        for c in selected
    )

    answer = call_openai(context_text, question)

    sources = [
        f'{c["id"]} – {c["topic"]}'
        for c in selected
    ]

    return answer, sources
