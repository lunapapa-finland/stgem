import math
from typing import Any

import numpy as np

import stgem.monitor.pystl.robustness as pystl


def _format_scalar(value: float) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float):
        if math.isfinite(value) and math.isclose(value, round(value), rel_tol=0.0, abs_tol=1e-9):
            return str(int(round(value)))
        return f"{value:g}"
    return str(value)


def _ensure_parentheses(expr: str) -> str:
    expr = expr.strip()
    if expr.startswith("(") and expr.endswith(")"):
        return expr
    return f"({expr})"


def _next_var(counter: dict[str, int], prefix: str) -> str:
    idx = counter.get(prefix, 0)
    counter[prefix] = idx + 1
    return f"{prefix}{idx if idx else ''}"


def stl_formula_to_equation_str(formula: Any, time_expr: str = "t", counter: dict[str, int] | None = None) -> str:
    if counter is None:
        counter = {}

    if isinstance(formula, pystl.Signal):
        return f"{formula.name}[{time_expr}]"

    if isinstance(formula, pystl.Constant):
        return _format_scalar(formula.val)

    if isinstance(formula, pystl.Sum):
        left = stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"({left} + {right})"

    if isinstance(formula, pystl.Subtract):
        left = stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"({left} - {right})"

    if isinstance(formula, pystl.Multiply):
        left = stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"({left} * {right})"

    if isinstance(formula, pystl.Divide):
        left = stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"({left} / {right})"

    if isinstance(formula, pystl.LessThan):
        left = stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"({right} - {left})"

    if isinstance(formula, pystl.GreaterThan):
        left = stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"({left} - {right})"

    if isinstance(formula, pystl.Abs):
        inner = stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        return f"abs({inner})"

    if isinstance(formula, pystl.Not):
        inner = stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        return f"-({inner})"

    if isinstance(formula, pystl.And):
        parts = [stl_formula_to_equation_str(f, time_expr, counter) for f in formula.formulas]
        return "min(" + ", ".join(parts) + ")"

    if isinstance(formula, pystl.Or):
        parts = [stl_formula_to_equation_str(f, time_expr, counter) for f in formula.formulas]
        return "max(" + ", ".join(parts) + ")"

    if isinstance(formula, pystl.Implication):
        left = stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"max(-({left}), {right})"

    if isinstance(formula, pystl.Global):
        tau = _next_var(counter, "tau")
        lower = _format_scalar(formula.lower_time_bound)
        upper = _format_scalar(formula.upper_time_bound)
        inner = _ensure_parentheses(
            stl_formula_to_equation_str(formula.formulas[0], f"{time_expr}+{tau}", counter)
        )
        return f"min_{{{tau} in [{lower},{upper}]}} {inner}"

    if isinstance(formula, pystl.Finally):
        tau = _next_var(counter, "tau")
        lower = _format_scalar(formula.lower_time_bound)
        upper = _format_scalar(formula.upper_time_bound)
        inner = _ensure_parentheses(
            stl_formula_to_equation_str(formula.formulas[0], f"{time_expr}+{tau}", counter)
        )
        return f"max_{{{tau} in [{lower},{upper}]}} {inner}"

    if isinstance(formula, pystl.Next):
        inner = stl_formula_to_equation_str(formula.formulas[0], f"{time_expr}+1", counter)
        return inner

    if isinstance(formula, pystl.Until):
        tau = _next_var(counter, "tau")
        theta = _next_var(counter, "theta")
        lower = _format_scalar(formula.lower_time_bound)
        upper = _format_scalar(formula.upper_time_bound)
        right_expr = stl_formula_to_equation_str(formula.formulas[1], f"{time_expr}+{tau}", counter)
        left_expr = _ensure_parentheses(
            stl_formula_to_equation_str(formula.formulas[0], f"{time_expr}+{theta}", counter)
        )
        inner_min = f"min_{{{theta} in [0,{tau}]}} {left_expr}"
        right_expr_wrapped = _ensure_parentheses(right_expr)
        inner_min_wrapped = _ensure_parentheses(inner_min)
        return f"max_{{{tau} in [{lower},{upper}]}} min({right_expr_wrapped}, {inner_min_wrapped})"

    if isinstance(formula, pystl.Equals):
        left = stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"equals({left}, {right})"

    return f"<{formula.__class__.__name__}>"


def goal_equation_string(goal: Any) -> str | None:
    formula = getattr(goal, "formula", None)
    if formula is None:
        return None
    try:
        return stl_formula_to_equation_str(formula)
    except Exception:  # pylint: disable=broad-except
        return None
