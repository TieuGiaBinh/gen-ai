# Dữ liệu giả để luyện tập
FAKE_RESULTS = {
    "TC-001": {"status": "pass", "duration_s": 12},
    "TC-002": {"status": "fail", "error": "Timeout khi chờ tín hiệu"},
    "TC-003": {"status": "pass", "duration_s": 8},
}


def get_test_result(test_id):
    """Hàm thật sự chạy khi LLM yêu cầu."""
    if test_id not in FAKE_RESULTS:
        return {"error": f"Không tìm thấy test case {test_id}"}
    return {"test_id": test_id, **FAKE_RESULTS[test_id]}


# Tờ giới thiệu cho LLM (giống bước 4)
TOOLS = [
    {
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
]

# Bảng tra: tên tool -> hàm Python
TOOL_FUNCTIONS = {"get_test_result": get_test_result}


def run_tool(name, arguments):
    """Tìm và chạy tool. Có lỗi thì trả về lỗi, không làm sập chương trình."""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"error": f"Không có tool tên {name}"}
    try:
        return function(**arguments)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
