import os
import sys

from google import genai

MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")

message = os.environ.get("USER_MESSAGE", "").strip()
if not message:
    sys.exit("Lỗi: chưa có tin nhắn (USER_MESSAGE).")
if not os.environ.get("GEMINI_API_KEY"):
    sys.exit("Lỗi: chưa có GEMINI_API_KEY. Kiểm tra lại GitHub Secrets.")

client = genai.Client()

interaction = client.interactions.create(
    model=MODEL,
    system_instruction="Bạn là trợ lý thân thiện. Trả lời ngắn gọn bằng tiếng Việt.",
    input=message,
    store=False,
)

print("Bạn:", message)
print("AI:", interaction.output_text)
print("Token đã dùng:", interaction.usage.total_tokens)
