import pytest
from tinyjarvis.agent.grounding import calculate


@pytest.mark.parametrize("expression,result", [("540 / 8",67.5),("540 / 45",12),("(17*60+15)-(16*60+40)",35)])
def test_checked_arithmetic(expression,result):
    assert calculate(expression) == result


@pytest.mark.parametrize("expression", ["__import__('os').getcwd()", "2**99999", "1/0", "True+1", "[1]*10", "1e100"])
def test_calculator_is_bounded_and_has_no_execution(expression):
    with pytest.raises((ValueError,ZeroDivisionError)):
        calculate(expression)
