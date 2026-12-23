"""Ask Gemini a single question and print the answer with its token usage.

This script is the entry point of the repo. The "Run harness" GitHub Actions
workflow (``.github/workflows/run.yml``) is started by hand, passes the typed
question through an environment variable and runs ``python main.py``.

Each run is one independent request: there is no conversation history, and
the script asks Google not to store the interaction.

Environment variables:
    QUESTION: The question to send to Gemini. Must not be blank.
    GEMINI_API_KEY: Gemini API key. In GitHub Actions it comes from the
        repository secret of the same name.
"""

import os
import sys

from google import genai

MODEL = "gemini-3.8-flash"
# System instruction sent with every request. It sets the assistant's role, the
# answer language (Vietnamese) and a 3-sentence limit to keep answers short.
SYSTEM = "Bạn là trợ lý QA. Trả lời bằng tiếng Việt, tối đa 3 câu."


def ask_llm(client, question):
    """Send one question to Gemini and return the full response.

    The whole response object is returned, not just the text, so the caller
    can also read metadata such as token usage.

    Args:
        client (genai.Client): Gemini client created with a valid API key.
        question (str): The user's question, sent as the request input.

    Returns:
        The ``Interaction`` object from the ``google-genai`` SDK. ``main``
        uses ``output_text`` (the answer) and ``usage`` (token counts).

    Raises:
        Exception: Any error from the ``google-genai`` SDK, such as an invalid
            API key, an unknown model, a rate limit or a network failure, is
            passed on to the caller unchanged.
    """
    return client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM,
        input=question,
        store=False,  # không nhờ Google lưu hội thoại
    )


def main():
    """Read the question from the environment, ask Gemini and print the result.

    Prints the question, the answer and the input/output token counts to
    stdout, which is where they appear in the GitHub Actions log.

    Raises:
        SystemExit: If ``QUESTION`` is missing or blank. The error message goes
            to stderr and the exit code is 1, so the workflow step fails.
        KeyError: If ``GEMINI_API_KEY`` is not set.
        ValueError: If ``GEMINI_API_KEY`` is set but empty.
    """
    # strip() makes a whitespace-only question count as missing, so no API call
    # is spent on it.
    question = os.environ.get("QUESTION", "").strip()
    if not question:
        sys.exit("LỖI: chưa có câu hỏi")

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    result = ask_llm(client, question)

    print("BẠN   :", question)
    print("GEMINI:", result.output_text)
    # Token counts show how much of the quota or cost each question uses.
    print("Token vào:", result.usage.total_input_tokens)
    print("Token ra :", result.usage.total_output_tokens)


if __name__ == "__main__":
    main()
