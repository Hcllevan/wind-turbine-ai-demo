from openai import OpenAI
import os

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)


def generate_answer(question: str, context_text: str) -> str:
    """
    Sinh câu trả lời AI dựa trên context RAG
    """

    prompt = f"""
Bạn là chuyên gia đào tạo về tua-bin điện gió.
Chỉ sử dụng thông tin trong tài liệu bên dưới để trả lời.
KHÔNG suy đoán, KHÔNG thêm kiến thức bên ngoài.

=== TÀI LIỆU ===
{context_text}

=== CÂU HỎI ===
{question}

Yêu cầu:
- Trả lời bằng tiếng Việt
- Văn phong đào tạo kỹ thuật
- Viết thành đoạn văn mạch lạc
- Không liệt kê máy móc
- Nếu tài liệu không đủ, nói rõ: "Tài liệu chưa đề cập chi tiết nội dung này"
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content.strip()
