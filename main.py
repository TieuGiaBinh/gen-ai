"""Run a multi-turn Gemini conversation from the command line.

This is the entry point of a small AI agent harness. It asks Gemini a list
of questions in order and resends the whole conversation on every turn, so
the model can use earlier questions and answers as its "memory".

The script is normally started by the ``Run harness`` GitHub Actions
workflow (``.github/workflows/run.yml``), which sets the environment
variables below.

Environment variables:
    GEMINI_API_KEY: API key for the Gemini API. Required.
    QUESTIONS: Questions to ask, separated by ``|``. Required.
"""

import os
import sys

from google import genai

MODEL = "gemini-3.5-flash"
# System prompt: act as a QA assistant, answer in Vietnamese, max 3 sentences.
SYSTEM = "Bạn là trợ lý QA. Trả lời bằng tiếng Việt, tối đa 3 câu."


def user_step(text):
    """Wrap the user's text in the step format Gemini expects.

    Args:
        text (str): The user's question or message.

    Returns:
        dict: A ``user_input`` step with a single text content item, ready
        to be added to the conversation history.

    Example:
        >>> user_step("Hi")
        {'type': 'user_input', 'content': [{'type': 'text', 'text': 'Hi'}]}
    """
    return {"type": "user_input", "content": [{"type": "text", "text": text}]}


def chat_once(client, history, question):
    """Send one question with the full history and record the reply.

    Args:
        client (genai.Client): Gemini API client.
        history (list[dict]): Conversation steps so far, oldest first.
            Modified in place: the question and every step returned by the
            model are appended to it.
        question (str): The user's question for this turn.

    Returns:
        The interaction object returned by the Gemini API. ``main`` reads
        its ``output_text`` and ``usage`` attributes.

    Note:
        The question is appended before the API call, so it stays in
        ``history`` even if the call fails.
    """
    history.append(user_step(question))

    result = client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM,
        input=history,  # bước 2 chỉ gửi question, giờ gửi cả lịch sử
        # The interaction is not kept for later retrieval, so the context
        # has to come from the history sent above.
        store=False,
    )

    # Keep every returned step, not just the answer text, so the next turn
    # sends back the complete conversation. Steps are converted to plain
    # dicts, like the ones user_step() builds, with unset fields left out.
    for step in result.steps:
        history.append(step.model_dump(exclude_none=True))
    return result


def main():
    """Ask every question in ``QUESTIONS`` and print each turn.

    All questions share one history, so later questions can refer to
    earlier ones. For each turn, prints the question, the answer, the
    number of history items and the number of input tokens.

    Raises:
        SystemExit: If ``QUESTIONS`` is missing or has no non-blank question.
        KeyError: If ``GEMINI_API_KEY`` is not set.
    """
    raw = os.environ.get("QUESTIONS", "")
    # Skip blank parts, e.g. from a trailing "|" or an accidental "||".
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
        print("---History---- /n", history)
        # Input tokens grow each turn because the whole history is resent.
        print("Token vào:", result.usage.total_input_tokens)


if __name__ == "__main__":
    main()
