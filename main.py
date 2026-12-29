"""Command-line entry point of the mini AI agent harness.

Asks Gemini one question and lets it use the tools declared in ``tools.py``:

1. Send the question, together with the tool declarations, to Gemini.
2. If Gemini requests tools, run them here and add the results to the history.
3. Call Gemini a second time so it can answer using those results.

The script is started by the ``Run harness`` GitHub Actions workflow
(``.github/workflows/run.yml``), which sets the environment variables below.

Environment variables:
    QUESTIONS: The question to ask. The whole value is sent as one message.
    GEMINI_API_KEY: API key for the Gemini API.
"""

import json
import os
import sys

from google import genai

from tools import TOOLS, run_tool

MODEL = "gemini-3.5-flash"
# System instruction: a QA assistant that answers in Vietnamese, 3 sentences max.
SYSTEM = "Bạn là trợ lý QA. Trả lời bằng tiếng Việt, tối đa 3 câu."


def call_llm(client, history):
    """Send the conversation to Gemini and record the steps it returns.

    ``history`` is modified in place: every returned step is appended to it,
    so the next call includes what Gemini said or requested in this one.

    Args:
        client (genai.Client): Authenticated Gemini client.
        history (list[dict]): Conversation steps so far, oldest first.

    Returns:
        The interaction returned by the API. ``main`` uses its ``steps``
        (e.g. ``function_call`` steps) and ``output_text`` (the answer text,
        empty if Gemini returned no text).

    Raises:
        APIError: If the request to the Gemini API fails, e.g. invalid key,
            rate limit or network error.
    """
    result = client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM,
        input=history,
        tools=TOOLS,
        # Nothing is kept on the server, so the full history must be sent on
        # every call.
        store=False,
    )
    # Save all steps, not only the text: a tool result sent later refers to the
    # function_call step it answers, so that step must be in the history too.
    for step in result.steps:
        history.append(step.model_dump(exclude_none=True))
    return result


def tool_result_step(call, output):
    """Wrap a tool's output in the step format that Gemini expects.

    Args:
        call (FunctionCallStep): The ``function_call`` step being answered.
            Its ``name`` and ``id`` are copied into the result.
        output (dict): Value returned by ``run_tool``. Must be
            JSON-serializable.

    Returns:
        A ``function_result`` step (dict) ready to append to the history, with
        ``output`` encoded as JSON text.
    """
    return {
        "type": "function_result",
        "name": call.name,
        "call_id": call.id,  # ghép kết quả với đúng yêu cầu
        "result": [
            # ensure_ascii=False keeps Vietnamese text readable instead of
            # turning it into \uXXXX escapes.
            {"type": "text", "text": json.dumps(output, ensure_ascii=False)}
        ],
    }


def main():
    """Ask Gemini the question from ``QUESTIONS`` and print the answer.

    Prints the question, each tool call with its output, and the final answer
    to stdout. At most one round of tool calls is executed: tools requested in
    the second response are not run.

    Raises:
        SystemExit: If ``QUESTIONS`` is missing or blank.
        KeyError: If ``GEMINI_API_KEY`` is not set.
        ValueError: If ``GEMINI_API_KEY`` is empty, e.g. the GitHub secret is
            missing.
        APIError: If a request to the Gemini API fails.
    """
    question = os.environ.get("QUESTIONS", "").strip()
    if not question:
        # Passing a string prints it to stderr and exits with code 1, which
        # marks the GitHub Actions job as failed.
        sys.exit("LỖI: chưa có câu hỏi")

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    history = [
        {"type": "user_input", "content": [{"type": "text", "text": question}]}
    ]
    print("BẠN:", question)
    print('history before 1st call:', history)
    
    # Lần gọi 1: Gemini trả lời luôn hoặc yêu cầu tool
    result = call_llm(client, history)
    print("1st:")
    for step in result.steps:
        if step.type == "function_call":
            print(f"  [function_call] {step.name}({step.arguments})")
        else:
            print(f"  [{step.type}]")
    print("  output_text:", repr(result.output_text))
    print('history after 1st call:', history)
    calls = [step for step in result.steps if step.type == "function_call"]
    print('calls are', calls)
    
    if calls:
        # Gemini may request several tools at once. Answer all of them before
        # calling it again.
        for call in calls:
            output = run_tool(call.name, call.arguments)
            print(f"TOOL: {call.name}({call.arguments}) -> {output}")
            history.append(tool_result_step(call, output))

        # Lần gọi 2: Gemini đọc kết quả tool rồi trả lời
        print('history before 2nd call', history)
        result = call_llm(client, history)
        print("2nd:")
        for step in result.steps:
            if step.type == "function_call":
                print(f"  [function_call] {step.name}({step.arguments})")
            else:
                print(f"  [{step.type}]")
        print("  output_text:", repr(result.output_text))
    print("GEMINI:", result.output_text)


if __name__ == "__main__":
    main()
