import json
import os
import sys

from google import genai

from tools import TOOLS, run_tool

MODEL = "gemini-3.8-flash"
SYSTEM = "Bạn là trợ lý QA. Trả lời bằng tiếng Việt, tối đa 3 câu."


def call_llm(client, history):
    """Gửi lịch sử cho Gemini, rồi lưu mọi bước trả về vào lịch sử."""
    result = client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM,
        input=history,
        tools=TOOLS,
        store=False,
    )
    for step in result.steps:
        history.append(step.model_dump(exclude_none=True))
    return result


def tool_result_step(call, output):
    """Đóng gói kết quả tool để gửi lại cho Gemini."""
    return {
        "type": "function_result",
        "name": call.name,
        "call_id": call.id,  # ghép kết quả với đúng yêu cầu
        "result": [
            {"type": "text", "text": json.dumps(output, ensure_ascii=False)}
        ],
    }


def main():
    question = os.environ.get("QUESTIONS", "").strip()
    if not question:
        sys.exit("LỖI: chưa có câu hỏi")

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    history = [
        {"type": "user_input", "content": [{"type": "text", "text": question}]}
    ]
    print("BẠN:", question)

    # Lần gọi 1: Gemini trả lời luôn hoặc yêu cầu tool
    result = call_llm(client, history)
    calls = [step for step in result.steps if step.type == "function_call"]

    if calls:
        for call in calls:
            output = run_tool(call.name, call.arguments)
            print(f"TOOL: {call.name}({call.arguments}) -> {output}")
            history.append(tool_result_step(call, output))

        # Lần gọi 2: Gemini đọc kết quả tool rồi trả lời
        result = call_llm(client, history)

    print("GEMINI:", result.output_text)


if __name__ == "__main__":
    main()
