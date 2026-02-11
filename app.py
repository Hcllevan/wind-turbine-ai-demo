import os
import streamlit as st

from backend.qa_engine import (
    load_pdf_chunks,
    build_vector_store,
    answer_question,
    VECTOR_STORE_PATH
)

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Wind Turbine AI Chatbot", layout="wide")
st.title("🌬️ Wind Turbine AI – Demo")

# =========================
# PATH SETUP (FIX LỆCH PATH)
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "pdf", "Data.pdf")

# =========================
# INIT
# =========================
if "initialized" not in st.session_state:
    st.session_state.initialized = False

if not st.session_state.initialized:
    with st.spinner("Đang khởi tạo dữ liệu..."):
        if not os.path.exists(PDF_PATH):
            st.error(f"❌ Không tìm thấy Data.pdf tại: {PDF_PATH}")
            st.stop()

        if not os.path.exists(VECTOR_STORE_PATH):
            chunks = load_pdf_chunks(PDF_PATH)
            build_vector_store(chunks)

    st.session_state.initialized = True

# =========================
# UI
# =========================
st.sidebar.header("Context")
layer = st.sidebar.selectbox(
    "Chọn lớp kiến thức",
    [
        "Overview",
        "Aerodynamics",
        "Mechanical",
        "Electrical",
        "Control"
    ]
)

question = st.text_input("Nhập câu hỏi về tua-bin điện gió")
submit = st.button("Gửi câu hỏi")

# =========================
# ACTION
# =========================
if submit and question.strip():
    with st.spinner("AI đang phân tích..."):
        answer, sources = answer_question(question, layer)

    st.subheader("📘 Trả lời")
    st.write(answer)

    with st.expander("📌 Nguồn kiến thức đã sử dụng"):
        for s in sources:
            st.write("- ", s)
