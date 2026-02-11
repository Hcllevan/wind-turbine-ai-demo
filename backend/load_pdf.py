import fitz  # PyMuPDF
import os

PDF_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "pdf")


def load_pdfs():
    documents = []

    for file in os.listdir(PDF_DIR):
        if not file.lower().endswith(".pdf"):
            continue

        path = os.path.join(PDF_DIR, file)
        doc = fitz.open(path)

        print(f"===== {file} =====")
        print(f"Số trang đọc được: {len(doc)}")

        for page_num, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if len(text) < 20:
                continue

            documents.append(
                {
                    "text": text,
                    "page": page_num,
                    "layer": "Overview",
                    "component": "General",
                    "source": file,
                }
            )

    return documents


if __name__ == "__main__":
    docs = load_pdfs()
    print(f"Tổng số đoạn tri thức: {len(docs)}")
    print(docs[0])
