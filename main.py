import os
import sys

from google import genai

MODEL = "gemini-3.8-flash"
SYSTEM = "Bạn là trợ lý QA. Trả lời bằng tiếng Việt, tối đa 3 câu."


def user_step(text):
    """Đóng gói câu của người dùng theo định dạng Gemini cần."""
    return {"type": "user_input", "content": [{"type": "text", "text": text}]}


def chat_once(client, history, question):
    """Gửi câu hỏi kèm toàn bộ lịch sử, rồi lưu câu trả lời vào lịch sử."""
    history.append(user_step(question))

    result = client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM,
        input=history,  # bước 2 chỉ gửi question, giờ gửi cả lịch sử
        store=False,
    )

    for step in result.steps:
        history.append(step.model_dump(exclude_none=True))
    return result


def main():
    raw = os.environ.get("QUESTIONS", "")
    questions = [q.strip() for q in raw.split("|") if q.strip()]
    if not questions:
        sys.exit("LỖI: chưa có câu hỏi")

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    history = []  # "trí nhớ" của agent

    for number, question in enumerate(questions, start=1):
        result = chat_once(client, history, question)
        print(f"--- Lượt {number} ---")
        print("BẠN   :", question)
        print("GEMINI:", result.output_text)
        print("Số mục trong lịch sử:", len(history))
        print("Token vào:", result.usage.total_input_tokens)


if __name__ == "__main__":
    main()
