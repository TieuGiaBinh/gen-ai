import os
import sys

from google import genai

MODEL = "gemini-3.8-flash"
SYSTEM = "Bạn là trợ lý QA. Trả lời bằng tiếng Việt, tối đa 3 câu."


def ask_llm(client, question):
    """Gửi một câu hỏi cho Gemini và trả về toàn bộ phản hồi."""
    return client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM,
        input=question,
        store=False,  # không nhờ Google lưu hội thoại
    )


def main():
    question = os.environ.get("QUESTION", "").strip()
    if not question:
        sys.exit("LỖI: chưa có câu hỏi")

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    result = ask_llm(client, question)

    print("BẠN   :", question)
    print("GEMINI:", result.output_text)
    print("Token vào:", result.usage.total_input_tokens)
    print("Token ra :", result.usage.total_output_tokens)


if __name__ == "__main__":
    main()
