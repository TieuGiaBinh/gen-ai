import os
import sys

message = os.environ.get("USER_MESSAGE", "(trống)")

print("Python:", sys.version.split()[0])
print("Bạn vừa gửi:", message)
print("Môi trường đã sẵn sàng!")
