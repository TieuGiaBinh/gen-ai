"""Tools that Gemini can call from the mini agent harness.

This module holds everything related to tools, so ``main.py`` only has to
handle the conversation with the LLM. It contains:

* ``FAKE_RESULTS``: in-memory practice data that stands in for a real test
  report.
* ``get_test_result``: the tool implementation.
* ``TOOLS``: the tool declarations sent to Gemini with every request.
* ``TOOL_FUNCTIONS``: the lookup table from tool name to Python function.
* ``run_tool``: the dispatcher that ``main.py`` calls for each
  ``function_call`` step returned by Gemini.

To add a tool, write its function, describe it in ``TOOLS`` and register it
in ``TOOL_FUNCTIONS``.
"""

# Dữ liệu giả để luyện tập
# Only failed test cases have an "error" key; passed ones have "duration_s".
FAKE_RESULTS = {
    "TC-001": {"status": "pass", "duration_s": 12},
    "TC-002": {"status": "fail", "error": "Timeout khi chờ tín hiệu"},
    "TC-003": {"status": "pass", "duration_s": 8},
}


def get_test_result(test_id):
    """Return the stored result of a test case.

    This is the function that actually runs when the LLM requests the
    ``get_test_result`` tool. An unknown ID is reported in the returned dict
    instead of raising, so the LLM can explain the problem to the user.

    Args:
        test_id (str): Test case ID, e.g. ``"TC-001"``. The match is exact
            and case-sensitive.

    Returns:
        A new dict with ``test_id``, ``status`` (``"pass"`` or ``"fail"``)
        and either ``duration_s`` (seconds, passed tests) or ``error``
        (failure reason, failed tests). If the ID does not exist, a dict
        with only an ``error`` message.

    Example:
        >>> get_test_result("TC-001")
        {'test_id': 'TC-001', 'status': 'pass', 'duration_s': 12}
    """
    if test_id not in FAKE_RESULTS:
        return {"error": f"Không tìm thấy test case {test_id}"}
    # Put the ID in the result so the LLM can tell results apart when it
    # requests several test cases in one turn.
    return {"test_id": test_id, **FAKE_RESULTS[test_id]}


# Tờ giới thiệu cho LLM (giống bước 4)
# The LLM never sees the Python code. It decides when to call a tool and which
# arguments to pass from these descriptions and the JSON Schema alone.
TOOLS = [
    {
        "type": "function",
        # Must match a key in TOOL_FUNCTIONS, otherwise run_tool() cannot find it.
        "name": "get_test_result",
        "description": (
            "Lấy kết quả chạy gần nhất của một test case theo mã. "
            "Dùng khi người dùng hỏi một test case pass hay fail."
        ),
        "parameters": {
            "type": "object",
            # Property names must match the Python parameter names because
            # run_tool() passes them as keyword arguments.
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
# This is also an allowlist: the LLM can only run functions registered here.
TOOL_FUNCTIONS = {"get_test_result": get_test_result}


def run_tool(name, arguments):
    """Find a tool by name and run it with the arguments from the LLM.

    Failures are returned as data instead of raised, so a wrong tool name or
    bad arguments from the LLM do not crash the program. ``main.py`` sends
    the returned dict back to Gemini as the tool result.

    Args:
        name (str): Tool name requested by the LLM. Must be a key in
            ``TOOL_FUNCTIONS``.
        arguments (dict): Keyword arguments for the tool, e.g.
            ``{"test_id": "TC-001"}``.

    Returns:
        The value returned by the tool. If the tool is unknown or raises an
        exception, a dict with only an ``error`` message.

    Example:
        >>> run_tool("get_test_result", {"test_id": "TC-003"})
        {'test_id': 'TC-003', 'status': 'pass', 'duration_s': 8}
        >>> run_tool("delete_all", {})
        {'error': 'Không có tool tên delete_all'}
    """
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"error": f"Không có tool tên {name}"}
    try:
        return function(**arguments)
    # Catch everything on purpose: the arguments come from the LLM, so missing
    # or unexpected ones (TypeError) must become a message it can react to.
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
