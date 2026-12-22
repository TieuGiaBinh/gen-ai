import os
import sys

from google import genai
from google.genai import types

# Thử lần lượt từ trên xuống: model đầu bận thì chuyển sang model sau
MODELS = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]

# 429: hết lượt gọi, 5xx: máy chủ Gemini bận hoặc lỗi tạm thời
TEMPORARY_ERRORS = {429, 500, 502, 503, 504}

message = os.environ.get("USER_MESSAGE", "").strip()
if not message:
    sys.exit("Lỗi: chưa có tin nhắn (USER_MESSAGE).")
if not os.environ.get("GEMINI_API_KEY"):
    sys.exit("Lỗi: chưa có GEMINI_API_KEY. Kiểm tra lại GitHub Secrets.")

# SDK tự thử lại: tối đa 3 lần cho mỗi model, chờ lâu dần giữa các lần
client = genai.Client(
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=3, initial_delay=2, max_delay=10)
    )
)


def call_llm(text):
    for model in MODELS:
        try:
            interaction = client.interactions.create(
                model=model,
                system_instruction="Bạn là trợ lý thân thiện. Trả lời ngắn gọn bằng tiếng Việt.",
                input=text,
                store=False,
            )
            return model, interaction
        except Exception as error:
            status = getattr(error, "status_code", None)
            if status not in TEMPORARY_ERRORS:
                raise  # lỗi thật (sai key, sai code...): dừng để còn sửa
            print(f"{model} đang bận (lỗi {status}), thử model tiếp theo...")
    sys.exit("Tất cả model đều đang bận. Hãy chạy lại sau vài phút.")


model, interaction = call_llm(message)

print("Bạn:", message)
print("AI:", interaction.output_text)
print("Model:", model)
print("Token đã dùng:", interaction.usage.total_tokens)
