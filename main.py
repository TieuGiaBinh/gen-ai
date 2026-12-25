"""Ask Gemini a QA question and show whether it wants to call a tool.

This is the entry point of a mini AI agent harness. It sends one question to
Gemini together with a description of the ``get_test_result`` tool, then prints
either the tool call Gemini requests or its direct text answer.

The tool itself is not implemented or executed here: the script stops after
showing the requested tool name, arguments and call ID.

Environment variables:
    QUESTIONS: The question to send. In GitHub Actions it comes from the
        ``questions`` input of ``.github/workflows/run.yml``.
    GEMINI_API_KEY: API key for the Gemini API, stored as a repository secret.

Example:
    Run locally from the repository root::

        QUESTIONS="TC-002 pass hay fail?" GEMINI_API_KEY=... python main.py
"""

import os
import sys

from google import genai

MODEL = "gemini-3.8-flash"
# System prompt: sets the assistant's role, answer language and maximum length.
SYSTEM = "Bạn là trợ lý QA. Trả lời bằng tiếng Việt, tối đa 3 câu."

# "Tờ giới thiệu" của tool, để LLM biết tool làm gì và cần gì
GET_TEST_RESULT = {
    "type": "function",
    "name": "get_test_result",
    # The model relies on this text to decide when to call the tool, so it says
    # both what the tool does and when to use it.
    "description": (
        "Lấy kết quả chạy gần nhất của một test case theo mã. "
        "Dùng khi người dùng hỏi một test case pass hay fail."
    ),
    # JSON Schema describing the arguments the model must provide.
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

# Every tool offered to the model; add new tool declarations to this list.
TOOLS = [GET_TEST_RESULT]


def main():
    """Send the question to Gemini and print its tool calls or answer.

    Reads the question from the ``QUESTIONS`` environment variable, makes one
    Gemini API request and prints the question, the type of each returned step,
    and then either every requested tool call or the final text answer.

    Raises:
        SystemExit: If ``QUESTIONS`` is missing or blank.
        KeyError: If ``GEMINI_API_KEY`` is not set.
    """
    question = os.environ.get("QUESTIONS", "").strip()
    if not question:
        # Passing a string prints it to stderr and exits with code 1, which
        # also marks the GitHub Actions step as failed.
        sys.exit("LỖI: chưa có câu hỏi")

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    result = client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM,
        input=question,
        tools=TOOLS,  # điểm mới của bước 4
        # Do not keep this interaction on the server; each run is independent.
        store=False,
    )

    print("BẠN:", question)
    print("Các bước trả về:", [step.type for step in result.steps])

    # The model never runs a tool itself. It only returns "function_call" steps
    # asking the harness to do so, and one response may contain several.
    calls = [step for step in result.steps if step.type == "function_call"]
    if calls:
        for call in calls:
            print("GEMINI MUỐN GỌI TOOL")
            print("  Tên tool:", call.name)
            print("  Tham số :", call.arguments)
            # This ID links a tool result back to the call that requested it.
            print("  Mã gọi  :", call.id)
    else:
        print("GEMINI TRẢ LỜI:", result.output_text)


if __name__ == "__main__":
    main()
