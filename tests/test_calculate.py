import pytest

from raf_adk.builtin_tools import evaluate_expression


def test_calculate_arithmetic():
    assert evaluate_expression("2 + 3 * 4") == "14"
    assert evaluate_expression("(2 + 3) * 4") == "20"
    assert evaluate_expression("-5 + 2") == "-3"
    assert evaluate_expression("1 / 2") == "0.5"
    assert evaluate_expression("7 // 2") == "3"


@pytest.mark.parametrize(
    "expression",
    [
        "import os",
        "__import__('os')",
        "os.system('ls')",
        "2 ** 40",
        "1 / 0",
        "open('x')",
        "'hi'",
        "True",
        "",
        "   ",
    ],
)
def test_calculate_rejects_anything_else(expression: str):
    with pytest.raises(ValueError):
        evaluate_expression(expression)
