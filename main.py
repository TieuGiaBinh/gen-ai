import os
import sys

from google import genai

MODEL = "gemini-3.8-flash"
SYSTEM = "Bạn là trợ lý QA. Trả lời bằng tiếng Việt, tối đa 3 câu."

# "Tờ giới thiệu" của tool, để LLM biết tool làm gì và cần gì
GET_TEST_RESULT = {
    "type": "function",
    "name": "get_test_result",
    "description": (
        "Lấy kết quả chạy gần nhất của một test case theo mã. "
        "Dùng khi người dùng hỏi một test case pass hay fail."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "test_id": {
                "type": "string",
                "description": "Mã test case, ví dụ TC-001",
            }
        },
        "required": ["test_id"],
    },
}

TOOLS = [GET_TEST_RESULT]


def main():
    question = os.environ.get("QUESTIONS", "").strip()
    if not question:
        sys.exit("LỖI: chưa có câu hỏi")

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    result = client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM,
        input=question,
        tools=TOOLS,  # điểm mới của bước 4
        store=False,
    )

    print("BẠN:", question)
    print("Các bước trả về:", [step.type for step in result.steps])

    calls = [step for step in result.steps if step.type == "function_call"]
    if calls:
        for call in calls:
            print("GEMINI MUỐN GỌI TOOL")
            print("  Tên tool:", call.name)
            print("  Tham số :", call.arguments)
            print("  Mã gọi  :", call.id)
    else:
        print("GEMINI TRẢ LỜI:", result.output_text)


if __name__ == "__main__":
    main()
