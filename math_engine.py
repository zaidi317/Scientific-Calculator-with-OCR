"""
OmniCalc Math Engine
Comprehensive symbolic and numerical calculation engine powered by SymPy, NumPy, and SciPy.
"""

from __future__ import annotations

import math
import re
from typing import Any

import mpmath
import numpy as np
import sympy as sp
from scipy import integrate, stats as scipy_stats
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _deg_sin(x):
    return sp.sin(x * sp.pi / 180)


def _deg_cos(x):
    return sp.cos(x * sp.pi / 180)


def _deg_tan(x):
    return sp.tan(x * sp.pi / 180)


def _deg_csc(x):
    return sp.csc(x * sp.pi / 180)


def _deg_sec(x):
    return sp.sec(x * sp.pi / 180)


def _deg_cot(x):
    return sp.cot(x * sp.pi / 180)


def _deg_asin(x):
    return sp.asin(x) * 180 / sp.pi


def _deg_acos(x):
    return sp.acos(x) * 180 / sp.pi


def _deg_atan(x):
    return sp.atan(x) * 180 / sp.pi


def _deg_atan2(y, x):
    return sp.atan2(y, x) * 180 / sp.pi


def _grad_sin(x):
    return sp.sin(x * sp.pi / 200)


def _grad_cos(x):
    return sp.cos(x * sp.pi / 200)


def _grad_tan(x):
    return sp.tan(x * sp.pi / 200)


def _grad_csc(x):
    return sp.csc(x * sp.pi / 200)


def _grad_sec(x):
    return sp.sec(x * sp.pi / 200)


def _grad_cot(x):
    return sp.cot(x * sp.pi / 200)


def _grad_asin(x):
    return sp.asin(x) * 200 / sp.pi


def _grad_acos(x):
    return sp.acos(x) * 200 / sp.pi


def _grad_atan(x):
    return sp.atan(x) * 200 / sp.pi


def _log10(x):
    return sp.log(x, 10)


def _log2(x):
    return sp.log(x, 2)


def _npr(n, r):
    return sp.factorial(n) / sp.factorial(n - r)


def _ncr(n, r):
    return sp.binomial(n, r)


def _nthroot(x, n):
    return sp.root(x, n)


def _mod(a, b):
    return sp.Mod(a, b)


def _build_local_dict(angle_mode: str = "rad") -> dict[str, Any]:
    """Build a safe symbol and function dictionary for SymPy parsing."""
    base: dict[str, Any] = {
        "pi": sp.pi,
        "e": sp.E,
        "E": sp.E,
        "i": sp.I,
        "I": sp.I,
        "tau": 2 * sp.pi,
        "phi": sp.GoldenRatio,
        "oo": sp.oo,
        "inf": sp.oo,
        "sqrt": sp.sqrt,
        "cbrt": sp.cbrt,
        "root": _nthroot,
        "nthroot": _nthroot,
        "abs": sp.Abs,
        "Abs": sp.Abs,
        "ln": sp.log,
        "log": sp.log,
        "log10": _log10,
        "log2": _log2,
        "exp": sp.exp,
        "factorial": sp.factorial,
        "gamma": sp.gamma,
        "floor": sp.floor,
        "ceil": sp.ceiling,
        "ceiling": sp.ceiling,
        "round": lambda v, n=0: sp.Float(round(float(sp.N(v)), int(n))),
        "sign": sp.sign,
        "mod": _mod,
        "Mod": sp.Mod,
        "gcd": sp.gcd,
        "lcm": sp.lcm,
        "nCr": _ncr,
        "C": _ncr,
        "comb": _ncr,
        "binomial": sp.binomial,
        "nPr": _npr,
        "P": _npr,
        "perm": _npr,
        "re": sp.re,
        "im": sp.im,
        "arg": sp.arg,
        "conj": sp.conjugate,
        "conjugate": sp.conjugate,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        "asinh": sp.asinh,
        "acosh": sp.acosh,
        "atanh": sp.atanh,
        "csch": sp.csch,
        "sech": sp.sech,
        "coth": sp.coth,
        "x": sp.Symbol("x"),
        "y": sp.Symbol("y"),
        "z": sp.Symbol("z"),
        "t": sp.Symbol("t"),
        "n": sp.Symbol("n"),
        "k": sp.Symbol("k"),
        "a": sp.Symbol("a"),
        "b": sp.Symbol("b"),
        "c": sp.Symbol("c"),
        "r": sp.Symbol("r"),
        "theta": sp.Symbol("theta"),
    }

    mode = (angle_mode or "rad").lower()
    if mode == "deg":
        base.update(
            {
                "sin": _deg_sin,
                "cos": _deg_cos,
                "tan": _deg_tan,
                "csc": _deg_csc,
                "sec": _deg_sec,
                "cot": _deg_cot,
                "asin": _deg_asin,
                "arcsin": _deg_asin,
                "acos": _deg_acos,
                "arccos": _deg_acos,
                "atan": _deg_atan,
                "arctan": _deg_atan,
                "atan2": _deg_atan2,
            }
        )
    elif mode == "grad":
        base.update(
            {
                "sin": _grad_sin,
                "cos": _grad_cos,
                "tan": _grad_tan,
                "csc": _grad_csc,
                "sec": _grad_sec,
                "cot": _grad_cot,
                "asin": _grad_asin,
                "arcsin": _grad_asin,
                "acos": _grad_acos,
                "arccos": _grad_acos,
                "atan": _grad_atan,
                "arctan": _grad_atan,
                "atan2": sp.atan2,
            }
        )
    else:
        base.update(
            {
                "sin": sp.sin,
                "cos": sp.cos,
                "tan": sp.tan,
                "csc": sp.csc,
                "sec": sp.sec,
                "cot": sp.cot,
                "asin": sp.asin,
                "arcsin": sp.asin,
                "acos": sp.acos,
                "arccos": sp.acos,
                "atan": sp.atan,
                "arctan": sp.atan,
                "atan2": sp.atan2,
            }
        )
    return base


def preprocess_expression(expr: str) -> str:
    """Normalize unicode math notation, percentages, and scientific notation into SymPy syntax."""
    if not expr or not expr.strip():
        raise ValueError("Expression cannot be empty.")

    s = expr.strip()

    # Replace common Unicode math symbols
    replacements = [
        ("×", "*"),
        ("⋅", "*"),
        ("·", "*"),
        ("÷", "/"),
        ("−", "-"),
        ("–", "-"),
        ("—", "-"),
        ("π", "pi"),
        ("τ", "tau"),
        ("φ", "phi"),
        ("∞", "oo"),
        ("≤", "<="),
        ("≥", ">="),
        ("≠", "!="),
        ("√", "sqrt"),
        ("∛", "cbrt"),
        ("²", "**2"),
        ("³", "**3"),
        ("⁴", "**4"),
        ("⁵", "**5"),
        ("°", "*pi/180"),
        ("^", "**"),
        ("²", "**2"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)

    # Convert percentage literals like 25% -> (25/100) when not followed by digit/letter (not modulo)
    s = re.sub(r"(\d+(?:\.\d+)?)%(?!\s*\d)", r"(\1/100)", s)

    # Convert 1.5e-4 or 2E6 safely (SymPy handles 1e-4, but handle 10E-3 etc.)
    # Handle implicit `|expr|` absolute value bars
    if s.count("|") >= 2 and s.count("|") % 2 == 0:
        s = re.sub(r"\|([^|]+)\|", r"abs(\1)", s)

    # Convert `log_10(x)` or `log_2(x)`
    s = re.sub(r"\blog_(\d+)\(", r"log(\1,", s)  # handled carefully below
    # Actually log(x, base) in SymPy takes (x, base), so fix log_base(x):
    s = re.sub(r"\blog\((\d+),([^)]+)\)", r"log(\2,\1)", s)

    # Convert factorial shorthand like `(n+1)!` or `5!` -> `factorial(...)`
    # Repeatedly replace trailing `!` not part of `!=`
    while re.search(r"(\d+|[a-zA-Z_]\w*|\([^()]+\))!(?!=)", s):
        s = re.sub(r"(\d+|[a-zA-Z_]\w*|\([^()]+\))!(?!=)", r"factorial(\1)", s)

    # Support `e^x` -> `E^x` (already mapped e->sp.E)
    # Fix `sqrt16` or `sqrt2` -> `sqrt(16)`, `sqrt(2)`
    s = re.sub(r"\bsqrt(\d+(?:\.\d+)?|[a-zA-Z])\b", r"sqrt(\1)", s)
    s = re.sub(r"\bcbrt(\d+(?:\.\d+)?|[a-zA-Z])\b", r"cbrt(\1)", s)

    return s


def safe_parse(expr: str, angle_mode: str = "rad", extra_symbols: set[str] | None = None) -> sp.Expr:
    """Safely parse a mathematical expression string into a SymPy expression."""
    cleaned = preprocess_expression(expr)
    local_dict = _build_local_dict(angle_mode)
    if extra_symbols:
        for sym in extra_symbols:
            if sym and sym not in local_dict and re.match(r"^[a-zA-Z_]\w*$", sym):
                local_dict[sym] = sp.Symbol(sym)

    # Also auto-register single-letter variables present in expression that aren't functions
    tokens = set(re.findall(r"\b[a-zA-Z]\b", cleaned))
    for tok in tokens:
        if tok not in local_dict:
            local_dict[tok] = sp.Symbol(tok)

    return parse_expr(cleaned, local_dict=local_dict, transformations=TRANSFORMATIONS)


def _format_numeric(val: sp.Expr, precision: int = 12) -> str | None:
    """Format a SymPy expression numerically when it has no free symbols."""
    if val.free_symbols:
        return None
    try:
        nval = sp.N(val, precision)
        if nval.is_real:
            f = float(nval)
            if math.isfinite(f):
                if abs(f - round(f)) < 1e-12 and abs(f) < 1e15:
                    return str(int(round(f)))
                formatted = f"{f:.{precision}g}"
                return formatted
        return str(nval).replace("*I", "i").replace("I", "i")
    except Exception:
        return None


def _expr_to_display(expr: sp.Expr) -> dict[str, Any]:
    """Return structured string, LaTeX, numeric, and rational representations of an expression."""
    simplified = sp.simplify(expr)
    exact_str = str(simplified).replace("**", "^").replace("*I", "i").replace("I", "i")
    latex_str = sp.latex(simplified)
    numeric_str = _format_numeric(simplified)

    fraction_str = None
    if isinstance(simplified, sp.Rational) and not isinstance(simplified, sp.Integer):
        fraction_str = f"{simplified.p}/{simplified.q}"
    elif not simplified.free_symbols:
        try:
            rat = sp.nsimplify(simplified, rational=True, tolerance=1e-10)
            if isinstance(rat, sp.Rational) and not isinstance(rat, sp.Integer) and rat.q <= 10000:
                fraction_str = f"{rat.p}/{rat.q}"
        except Exception:
            pass

    polar_str = None
    if not simplified.free_symbols and simplified.has(sp.I):
        try:
            mag = sp.N(sp.Abs(simplified), 6)
            ang = sp.N(sp.arg(simplified) * 180 / sp.pi, 6)
            polar_str = f"{mag} ∠ {ang}°"
        except Exception:
            pass

    return {
        "exact": exact_str,
        "latex": latex_str,
        "numeric": numeric_str,
        "fraction": fraction_str,
        "polar": polar_str,
    }


def evaluate_expression(expr: str, angle_mode: str = "rad") -> dict[str, Any]:
    """Evaluate a general arithmetic, scientific, complex, or symbolic expression."""
    s = expr.strip()

    # Check if user typed an equation/inequality inside standard input -> route seamlessly
    if any(op in s for op in ["=", "<", ">"]):
        return solve_equation(s, angle_mode=angle_mode)

    parsed = safe_parse(s, angle_mode=angle_mode)
    simplified = sp.simplify(parsed)
    display = _expr_to_display(simplified)

    return {
        "mode": "expression",
        "input": expr,
        "parsed": str(parsed).replace("**", "^"),
        **display,
        "steps": [
            {"title": "Parsed Expression", "text": str(parsed).replace("**", "^"), "latex": sp.latex(parsed)},
            {
                "title": "Simplified Result",
                "text": display["numeric"] if display["numeric"] and display["exact"] != display["numeric"] else display["exact"],
                "latex": display["latex"],
            },
        ],
    }


def _quadratic_steps(expr: sp.Expr, var: sp.Symbol) -> list[dict[str, str]]:
    """Generate human-readable step-by-step solutions for quadratic equations."""
    poly = sp.Poly(expr, var)
    a, b, c = poly.all_coeffs()
    disc = sp.simplify(b**2 - 4 * a * c)
    steps = [
        {
            "title": "Standard Quadratic Form",
            "text": f"({a})*{var}^2 + ({b})*{var} + ({c}) = 0",
            "latex": f"{sp.latex(a * var**2 + b * var + c)} = 0",
        },
        {
            "title": "Identify Coefficients",
            "text": f"a = {a}, b = {b}, c = {c}",
            "latex": f"a = {sp.latex(a)},\\; b = {sp.latex(b)},\\; c = {sp.latex(c)}",
        },
        {
            "title": "Compute Discriminant (Δ = b² - 4ac)",
            "text": f"Δ = ({b})² - 4({a})({c}) = {disc}",
            "latex": f"\\Delta = ({sp.latex(b)})^2 - 4({sp.latex(a)})({sp.latex(c)}) = {sp.latex(disc)}",
        },
        {
            "title": "Apply Quadratic Formula",
            "text": f"{var} = (-({b}) ± √({disc})) / (2·{a})",
            "latex": f"{sp.latex(var)} = \\frac{{-{sp.latex(b)} \\pm \\sqrt{{{sp.latex(disc)}}}}}{{2({sp.latex(a)})}}",
        },
    ]
    return steps


def _linear_steps(expr: sp.Expr, var: sp.Symbol) -> list[dict[str, str]]:
    """Generate human-readable step-by-step solutions for linear equations."""
    poly = sp.Poly(expr, var)
    a, b = poly.all_coeffs()
    rhs = sp.simplify(-b)
    sol = sp.simplify(rhs / a)
    steps = [
        {
            "title": "Standard Linear Form",
            "text": f"{sp.simplify(a * var + b)} = 0",
            "latex": f"{sp.latex(sp.simplify(a * var + b))} = 0",
        },
        {
            "title": "Isolate Variable Term",
            "text": f"{a}·{var} = {rhs}",
            "latex": f"{sp.latex(a * var)} = {sp.latex(rhs)}",
        },
        {
            "title": f"Divide Both Sides by {a}",
            "text": f"{var} = {sol}",
            "latex": f"{sp.latex(var)} = {sp.latex(sol)}",
        },
    ]
    return steps


def solve_equation(
    equation_str: str,
    variable: str | None = None,
    action: str = "solve",
    angle_mode: str = "rad",
) -> dict[str, Any]:
    """Solve equations, inequalities, systems of equations, or perform algebraic manipulations."""
    raw = equation_str.strip()
    if not raw:
        raise ValueError("Please enter an equation or expression.")

    # Algebraic transforms when explicitly requested (simplify/expand/factor/apart)
    if action in {"simplify", "expand", "factor", "apart", "together"} and "=" not in raw:
        expr = safe_parse(raw, angle_mode=angle_mode)
        fn_map = {
            "simplify": sp.simplify,
            "expand": sp.expand,
            "factor": sp.factor,
            "apart": sp.apart,
            "together": sp.together,
        }
        result = fn_map[action](expr)
        display = _expr_to_display(result)
        return {
            "mode": f"algebra_{action}",
            "input": raw,
            **display,
            "steps": [
                {"title": "Original Expression", "text": str(expr).replace("**", "^"), "latex": sp.latex(expr)},
                {"title": f"After {action.title()}", "text": display["exact"], "latex": display["latex"]},
            ],
        }

    # Split system of equations on `;`, `\n`, or `,` (only if multiple `=` exist across parts)
    parts = [p.strip() for p in re.split(r"[;\n]+", raw) if p.strip()]
    if len(parts) == 1 and raw.count("=") > 1 and "," in raw:
        parts = [p.strip() for p in raw.split(",") if p.strip()]

    # Inequality detection (single line)
    if len(parts) == 1 and any(op in parts[0] for op in ["<=", ">=", "<", ">"]):
        cleaned = preprocess_expression(parts[0])
        ineq_match = re.match(r"^(.*?)(<=|>=|<|>)(.*)$", cleaned)
        if not ineq_match:
            raise ValueError("Could not parse inequality.")
        lhs_s, op, rhs_s = ineq_match.groups()
        lhs = safe_parse(lhs_s, angle_mode=angle_mode)
        rhs = safe_parse(rhs_s, angle_mode=angle_mode)
        free_syms = sorted(list((lhs - rhs).free_symbols), key=lambda s: s.name)
        var = sp.Symbol(variable) if variable else (free_syms[0] if free_syms else sp.Symbol("x"))
        rel_map = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}
        ineq = rel_map[op](lhs, rhs)
        sol = sp.reduce_inequalities(ineq, var)
        return {
            "mode": "inequality",
            "input": raw,
            "variable": var.name,
            "exact": str(sol).replace("**", "^"),
            "latex": sp.latex(sol),
            "numeric": None,
            "steps": [
                {"title": "Parsed Inequality", "text": f"{lhs} {op} {rhs}", "latex": sp.latex(ineq)},
                {"title": "Reduced Solution Set", "text": str(sol), "latex": sp.latex(sol)},
            ],
        }

    # Single or system of equations
    eqs: list[sp.Eq] = []
    all_symbols: set[sp.Symbol] = set()
    for p in parts:
        if "=" in p:
            sides = p.split("=")
            if len(sides) != 2:
                raise ValueError(f"Invalid equation format: '{p}'")
            lhs = safe_parse(sides[0], angle_mode=angle_mode)
            rhs = safe_parse(sides[1], angle_mode=angle_mode)
            eq = sp.Eq(lhs, rhs)
            eqs.append(eq)
            all_symbols.update((lhs - rhs).free_symbols)
        else:
            expr = safe_parse(p, angle_mode=angle_mode)
            eqs.append(sp.Eq(expr, 0))
            all_symbols.update(expr.free_symbols)

    if not all_symbols:
        # Constant equality check, e.g., 2+2 = 4
        checks = [bool(sp.simplify(eq.lhs - eq.rhs) == 0) for eq in eqs]
        ans = "True" if all(checks) else "False"
        return {
            "mode": "identity_check",
            "input": raw,
            "exact": ans,
            "latex": f"\\text{{{ans}}}",
            "numeric": None,
            "steps": [{"title": "Identity Verification", "text": f"{raw} is {ans}", "latex": f"\\text{{{ans}}}"}],
        }

    sorted_syms = sorted(list(all_symbols), key=lambda s: (s.name != "x", s.name != "y", s.name))

    # System of multiple equations
    if len(eqs) > 1:
        sol = sp.solve(eqs, sorted_syms, dict=True)
        if not sol:
            return {
                "mode": "system",
                "input": raw,
                "exact": "No solution",
                "latex": "\\text{No solution}",
                "numeric": None,
                "solutions": [],
                "steps": [
                    {
                        "title": "System of Equations",
                        "text": "; ".join(f"{e.lhs} = {e.rhs}" for e in eqs),
                        "latex": "\\begin{cases} " + " \\\\ ".join(sp.latex(e) for e in eqs) + " \\end{cases}",
                    },
                    {"title": "Result", "text": "The system is inconsistent (no solution).", "latex": "\\emptyset"},
                ],
            }

        formatted_solutions = []
        latex_parts = []
        for idx, item in enumerate(sol):
            pair_str = ", ".join(f"{k} = {sp.simplify(v)}" for k, v in item.items())
            pair_num = ", ".join(
                f"{k} ≈ {_format_numeric(v) or sp.simplify(v)}" for k, v in item.items()
            )
            formatted_solutions.append({"text": pair_str, "numeric": pair_num})
            latex_parts.append(",\\; ".join(f"{sp.latex(k)} = {sp.latex(sp.simplify(v))}" for k, v in item.items()))

        return {
            "mode": "system",
            "input": raw,
            "exact": " | ".join(s["text"] for s in formatted_solutions),
            "numeric": " | ".join(s["numeric"] for s in formatted_solutions),
            "latex": " \\quad \\text{or} \\quad ".join(latex_parts),
            "solutions": formatted_solutions,
            "steps": [
                {
                    "title": "System of Equations",
                    "text": "; ".join(f"{e.lhs} = {e.rhs}" for e in eqs),
                    "latex": "\\begin{cases} " + " \\\\ ".join(sp.latex(e) for e in eqs) + " \\end{cases}",
                },
                {
                    "title": f"Solved for {', '.join(s.name for s in sorted_syms)}",
                    "text": " | ".join(s["text"] for s in formatted_solutions),
                    "latex": " \\quad \\text{or} \\quad ".join(latex_parts),
                },
            ],
        }

    # Single equation
    eq = eqs[0]
    target_var = sp.Symbol(variable) if variable else sorted_syms[0]
    diff_expr = sp.simplify(eq.lhs - eq.rhs)

    steps: list[dict[str, str]] = [
        {"title": "Original Equation", "text": f"{eq.lhs} = {eq.rhs}", "latex": sp.latex(eq)}
    ]

    # Generate analytical steps for linear or quadratic polynomials
    try:
        if diff_expr.is_polynomial(target_var):
            deg = sp.degree(diff_expr, target_var)
            if deg == 1:
                steps.extend(_linear_steps(diff_expr, target_var))
            elif deg == 2:
                steps.extend(_quadratic_steps(diff_expr, target_var))
    except Exception:
        pass

    solutions = sp.solve(eq, target_var)
    numeric_fallback = False
    if not solutions and len(sorted_syms) == 1:
        # Try numerical root finding via nsolve as fallback for transcendental equations
        for guess in [0.0, 1.0, -1.0, 2.0, -2.0, 0.5]:
            try:
                root = sp.nsolve(diff_expr, target_var, guess)
                if root is not None:
                    solutions = [sp.nsimplify(root, tolerance=1e-10) if abs(float(sp.re(root))) < 1e6 else root]
                    numeric_fallback = True
                    break
            except Exception:
                continue

    if not solutions:
        return {
            "mode": "equation",
            "input": raw,
            "variable": target_var.name,
            "exact": "No closed-form solution found",
            "latex": "\\text{No closed-form solution found}",
            "numeric": None,
            "solutions": [],
            "steps": steps,
        }

    sol_strs = []
    num_strs = []
    latex_sols = []
    for sol in solutions:
        simp = sp.simplify(sol)
        sol_strs.append(f"{target_var.name} = {str(simp).replace('**', '^').replace('*I', 'i').replace('I', 'i')}")
        num = _format_numeric(simp)
        num_strs.append(f"{target_var.name} ≈ {num}" if num else sol_strs[-1])
        latex_sols.append(f"{sp.latex(target_var)} = {sp.latex(simp)}")

    steps.append(
        {
            "title": "Numerical Approximation (nsolve)" if numeric_fallback else "Final Solution(s)",
            "text": ", ".join(sol_strs),
            "latex": ",\\quad ".join(latex_sols),
        }
    )

    return {
        "mode": "equation",
        "input": raw,
        "variable": target_var.name,
        "exact": ", ".join(sol_strs),
        "numeric": ", ".join(num_strs),
        "latex": ",\\quad ".join(latex_sols),
        "solutions": sol_strs,
        "steps": steps,
    }


def compute_calculus(
    operation: str,
    expr_str: str,
    variable: str = "x",
    order: int = 1,
    lower: str | None = None,
    upper: str | None = None,
    point: str | None = None,
    direction: str = "+-",
    angle_mode: str = "rad",
) -> dict[str, Any]:
    """Perform derivatives, integrals, limits, Taylor series, summations, products, and ODEs."""
    op = operation.lower().strip()
    var = sp.Symbol(variable or "x")

    if op == "ode":
        # Support y'' + y = 0, y' = 2*x*y, or dy/dx = ...
        y = sp.Function("y")
        s = expr_str.strip()
        s = s.replace("dy/dx", "y'(x)").replace("d²y/dx²", "y''(x)")
        s = re.sub(r"\by''(?:\(x\))?", "Derivative(y(x), x, 2)", s)
        s = re.sub(r"\by'(?:\(x\))?", "Derivative(y(x), x)", s)
        s = re.sub(r"\by\b(?!\s*\()", "y(x)", s)
        local = _build_local_dict(angle_mode)
        local.update({"y": y, "Derivative": sp.Derivative})
        if "=" in s:
            lhs_s, rhs_s = s.split("=", 1)
            lhs = parse_expr(preprocess_expression(lhs_s), local_dict=local, transformations=TRANSFORMATIONS)
            rhs = parse_expr(preprocess_expression(rhs_s), local_dict=local, transformations=TRANSFORMATIONS)
            ode_eq = sp.Eq(lhs, rhs)
        else:
            lhs = parse_expr(preprocess_expression(s), local_dict=local, transformations=TRANSFORMATIONS)
            ode_eq = sp.Eq(lhs, 0)
        sol = sp.dsolve(ode_eq, y(var))
        return {
            "mode": "calculus_ode",
            "exact": str(sol).replace("**", "^"),
            "latex": sp.latex(sol),
            "numeric": None,
            "steps": [
                {"title": "Differential Equation", "text": str(ode_eq), "latex": sp.latex(ode_eq)},
                {"title": "General Solution", "text": str(sol).replace("**", "^"), "latex": sp.latex(sol)},
            ],
        }

    expr = safe_parse(expr_str, angle_mode=angle_mode, extra_symbols={var.name})

    if op == "derivative":
        deriv = sp.simplify(sp.diff(expr, var, max(1, int(order))))
        display = _expr_to_display(deriv)
        steps = [
            {"title": "Function", "text": f"f({var}) = {expr}", "latex": f"f({sp.latex(var)}) = {sp.latex(expr)}"},
            {
                "title": f"Order-{order} Derivative w.r.t. {var}",
                "text": display["exact"],
                "latex": f"\\frac{{d^{order if order > 1 else ''}}}{{d{sp.latex(var)}{'^' + str(order) if order > 1 else ''}}} = {display['latex']}",
            },
        ]
        if point is not None and point.strip() != "":
            pt = safe_parse(point, angle_mode=angle_mode)
            val_at = sp.simplify(deriv.subs(var, pt))
            f_at = sp.simplify(expr.subs(var, pt))
            tangent = sp.simplify(val_at * (var - pt) + f_at)
            num_at = _format_numeric(val_at)
            steps.append(
                {
                    "title": f"Evaluated at {var} = {point}",
                    "text": f"f'({point}) = {val_at}" + (f" (≈ {num_at})" if num_at else ""),
                    "latex": f"f'({sp.latex(pt)}) = {sp.latex(val_at)}",
                }
            )
            if int(order) == 1:
                steps.append(
                    {
                        "title": "Tangent Line Equation",
                        "text": f"y = {tangent}",
                        "latex": f"y = {sp.latex(tangent)}",
                    }
                )
        return {"mode": "calculus_derivative", **display, "steps": steps}

    if op == "integral":
        if lower is not None and upper is not None and lower.strip() != "" and upper.strip() != "":
            lo = safe_parse(lower, angle_mode=angle_mode)
            hi = safe_parse(upper, angle_mode=angle_mode)
            antideriv = sp.integrate(expr, var)
            res = sp.integrate(expr, (var, lo, hi))
            if res.has(sp.Integral):
                # Numerical fallback via SciPy / mpmath
                f_num = sp.lambdify(var, expr, modules=["mpmath"])
                val = mpmath.quad(lambda v: f_num(v), [mpmath.mpf(str(sp.N(lo))), mpmath.mpf(str(sp.N(hi)))])
                num_str = str(mpmath.nstr(val, 12))
                return {
                    "mode": "calculus_integral_definite",
                    "exact": num_str,
                    "numeric": num_str,
                    "latex": f"\\int_{{{sp.latex(lo)}}}^{{{sp.latex(hi)}}} {sp.latex(expr)}\\,d{sp.latex(var)} \\approx {num_str}",
                    "steps": [
                        {"title": "Definite Integral (Numerical Integration)", "text": f"≈ {num_str}", "latex": f"\\approx {num_str}"}
                    ],
                }
            display = _expr_to_display(res)
            return {
                "mode": "calculus_integral_definite",
                **display,
                "steps": [
                    {
                        "title": "Antiderivative",
                        "text": str(antideriv).replace("**", "^"),
                        "latex": f"F({sp.latex(var)}) = {sp.latex(antideriv)}",
                    },
                    {
                        "title": f"Evaluate from {lower} to {upper}",
                        "text": display["exact"],
                        "latex": f"\\int_{{{sp.latex(lo)}}}^{{{sp.latex(hi)}}} {sp.latex(expr)}\\,d{sp.latex(var)} = {display['latex']}",
                    },
                ],
            }
        else:
            res = sp.integrate(expr, var)
            display = _expr_to_display(res)
            display["exact"] = f"{display['exact']} + C"
            display["latex"] = f"{display['latex']} + C"
            return {
                "mode": "calculus_integral_indefinite",
                **display,
                "steps": [
                    {
                        "title": "Indefinite Integral",
                        "text": display["exact"],
                        "latex": f"\\int {sp.latex(expr)}\\,d{sp.latex(var)} = {display['latex']}",
                    }
                ],
            }

    if op == "limit":
        pt = safe_parse(point or "0", angle_mode=angle_mode)
        dir_arg = direction if direction in {"+", "-", "+-"} else "+-"
        res = sp.limit(expr, var, pt, dir=dir_arg)
        display = _expr_to_display(res)
        return {
            "mode": "calculus_limit",
            **display,
            "steps": [
                {
                    "title": f"Limit as {var} → {point or '0'} ({dir_arg})",
                    "text": display["exact"],
                    "latex": f"\\lim_{{{sp.latex(var)} \\to {sp.latex(pt)}}} {sp.latex(expr)} = {display['latex']}",
                }
            ],
        }

    if op == "series":
        pt = safe_parse(point or "0", angle_mode=angle_mode)
        n_order = max(1, min(15, int(order)))
        res = sp.series(expr, var, pt, n=n_order + 1)
        poly_only = res.removeO()
        return {
            "mode": "calculus_series",
            "exact": str(res).replace("**", "^"),
            "latex": sp.latex(res),
            "numeric": None,
            "steps": [
                {
                    "title": f"Taylor Expansion around {var} = {point or '0'} (order {n_order})",
                    "text": str(res).replace("**", "^"),
                    "latex": sp.latex(res),
                },
                {"title": "Polynomial Truncation", "text": str(poly_only).replace("**", "^"), "latex": sp.latex(poly_only)},
            ],
        }

    if op in {"sum", "product"}:
        lo = safe_parse(lower or "1", angle_mode=angle_mode)
        hi = safe_parse(upper or "10", angle_mode=angle_mode)
        res = sp.summation(expr, (var, lo, hi)) if op == "sum" else sp.product(expr, (var, lo, hi))
        display = _expr_to_display(res)
        sym_tex = "\\sum" if op == "sum" else "\\prod"
        return {
            "mode": f"calculus_{op}",
            **display,
            "steps": [
                {
                    "title": f"{op.title()} Evaluation",
                    "text": display["exact"],
                    "latex": f"{sym_tex}_{{{sp.latex(var)}={sp.latex(lo)}}}^{{{sp.latex(hi)}}} {sp.latex(expr)} = {display['latex']}",
                }
            ],
        }

    raise ValueError(f"Unsupported calculus operation: {operation}")


def _to_sympy_matrix(grid: list[list[str | float | int]]) -> sp.Matrix:
    if not grid or not grid[0]:
        raise ValueError("Matrix cannot be empty.")
    parsed_rows = []
    cols = len(grid[0])
    for row in grid:
        if len(row) != cols:
            raise ValueError("All matrix rows must have the same number of columns.")
        parsed_rows.append([safe_parse(str(cell)) if str(cell).strip() else sp.Integer(0) for cell in row])
    return sp.Matrix(parsed_rows)


def _matrix_to_json(mat: sp.Matrix) -> dict[str, Any]:
    rows = []
    num_rows = []
    for r in range(mat.rows):
        row_vals = []
        num_vals = []
        for c in range(mat.cols):
            val = sp.simplify(mat[r, c])
            row_vals.append(str(val).replace("**", "^"))
            num = _format_numeric(val, precision=8)
            num_vals.append(num if num is not None else row_vals[-1])
        rows.append(row_vals)
        num_rows.append(num_vals)
    return {"matrix": rows, "numeric_matrix": num_rows, "latex": sp.latex(mat)}


def compute_matrix(
    operation: str,
    matrix_a: list[list[Any]],
    matrix_b: list[list[Any]] | None = None,
    vector_b: list[Any] | None = None,
) -> dict[str, Any]:
    """Perform linear algebra operations on matrices."""
    A = _to_sympy_matrix(matrix_a)
    op = operation.lower().strip()

    if op in {"add", "sub", "mul"}:
        if matrix_b is None:
            raise ValueError("Matrix B is required for this operation.")
        B = _to_sympy_matrix(matrix_b)
        if op == "add":
            if A.shape != B.shape:
                raise ValueError(f"Dimension mismatch: {A.shape} vs {B.shape}")
            res = A + B
        elif op == "sub":
            if A.shape != B.shape:
                raise ValueError(f"Dimension mismatch: {A.shape} vs {B.shape}")
            res = A - B
        else:
            if A.cols != B.rows:
                raise ValueError(f"Cannot multiply {A.shape} by {B.shape}")
            res = A * B
        return {"operation": op, **_matrix_to_json(res)}

    if op == "transpose":
        return {"operation": op, **_matrix_to_json(A.T)}

    if op == "rref":
        rref_mat, pivots = A.rref()
        return {"operation": op, "pivots": list(pivots), **_matrix_to_json(rref_mat)}

    if op == "rank":
        r = int(A.rank())
        return {"operation": op, "scalar": str(r), "latex": str(r)}

    if op == "det":
        if A.rows != A.cols:
            raise ValueError("Determinant requires a square matrix.")
        d = sp.simplify(A.det())
        return {"operation": op, "scalar": str(d).replace("**", "^"), **_expr_to_display(d)}

    if op == "trace":
        if A.rows != A.cols:
            raise ValueError("Trace requires a square matrix.")
        t = sp.simplify(A.trace())
        return {"operation": op, "scalar": str(t).replace("**", "^"), **_expr_to_display(t)}

    if op == "inv":
        if A.rows != A.cols:
            raise ValueError("Inverse requires a square matrix.")
        if A.det() == 0:
            raise ValueError("Matrix is singular (determinant = 0) and has no inverse.")
        return {"operation": op, **_matrix_to_json(A.inv())}

    if op == "eigen":
        if A.rows != A.cols:
            raise ValueError("Eigenvalues require a square matrix.")
        eig_vects = A.eigenvects()
        items = []
        for val, mult, vects in eig_vects:
            disp = _expr_to_display(val)
            vec_strs = [[str(sp.simplify(x)).replace("**", "^") for x in v] for v in vects]
            items.append(
                {
                    "eigenvalue": disp["exact"],
                    "numeric": disp["numeric"],
                    "multiplicity": int(mult),
                    "eigenvectors": vec_strs,
                    "latex": disp["latex"],
                }
            )
        return {"operation": op, "eigenpairs": items}

    if op == "solve":
        if vector_b is None:
            raise ValueError("Right-hand side vector b is required.")
        b_mat = _to_sympy_matrix([[v] for v in vector_b])
        if A.rows != b_mat.rows:
            raise ValueError(f"Row count mismatch: A has {A.rows} rows, b has {b_mat.rows}.")
        sol = A.LUsolve(b_mat) if A.rows == A.cols and A.det() != 0 else A.gauss_jordan_solve(b_mat)[0]
        return {"operation": op, **_matrix_to_json(sol)}

    if op == "lu":
        if A.rows != A.cols:
            raise ValueError("LU decomposition requires a square matrix.")
        L, U, _ = A.LUdecomposition()
        return {"operation": op, "L": _matrix_to_json(L), "U": _matrix_to_json(U)}

    raise ValueError(f"Unsupported matrix operation: {operation}")


def compute_statistics(
    mode: str,
    data: list[float] | None = None,
    x_data: list[float] | None = None,
    y_data: list[float] | None = None,
    dist: str | None = None,
    params: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute descriptive statistics, linear regression, or probability distributions."""
    m = mode.lower().strip()

    if m == "descriptive":
        if not data:
            raise ValueError("Please enter at least one number.")
        arr = np.array(data, dtype=float)
        sorted_arr = np.sort(arr)
        n = len(arr)
        mean = float(np.mean(arr))
        median = float(np.median(arr))
        mode_res = scipy_stats.mode(arr, keepdims=True)
        q1, q3 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
        var_pop = float(np.var(arr, ddof=0))
        var_samp = float(np.var(arr, ddof=1)) if n > 1 else 0.0
        std_pop = float(np.std(arr, ddof=0))
        std_samp = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        pos_arr = arr[arr > 0]
        geom_mean = float(scipy_stats.gmean(pos_arr)) if len(pos_arr) == n else None
        harm_mean = float(scipy_stats.hmean(pos_arr)) if len(pos_arr) == n else None
        skew = float(scipy_stats.skew(arr)) if n > 2 else 0.0
        kurt = float(scipy_stats.kurtosis(arr)) if n > 3 else 0.0
        hist_counts, hist_edges = np.histogram(arr, bins="auto")

        return {
            "mode": "descriptive",
            "count": n,
            "sum": float(np.sum(arr)),
            "mean": mean,
            "median": median,
            "mode_value": float(mode_res.mode[0]),
            "mode_count": int(mode_res.count[0]),
            "min": float(sorted_arr[0]),
            "max": float(sorted_arr[-1]),
            "range": float(sorted_arr[-1] - sorted_arr[0]),
            "q1": q1,
            "q3": q3,
            "iqr": q3 - q1,
            "variance_sample": var_samp,
            "variance_population": var_pop,
            "std_sample": std_samp,
            "std_population": std_pop,
            "geometric_mean": geom_mean,
            "harmonic_mean": harm_mean,
            "skewness": skew,
            "kurtosis": kurt,
            "sorted": sorted_arr.tolist(),
            "histogram": {
                "counts": hist_counts.tolist(),
                "edges": [float(e) for e in hist_edges],
            },
        }

    if m == "regression":
        if not x_data or not y_data or len(x_data) != len(y_data) or len(x_data) < 2:
            raise ValueError("Provide equal-length X and Y lists with at least 2 points.")
        res = scipy_stats.linregress(x_data, y_data)
        return {
            "mode": "regression",
            "slope": float(res.slope),
            "intercept": float(res.intercept),
            "r_value": float(res.rvalue),
            "r_squared": float(res.rvalue**2),
            "p_value": float(res.pvalue),
            "std_err": float(res.stderr),
            "equation": f"y = {res.slope:.6g}x + {res.intercept:.6g}",
            "points": [{"x": float(x), "y": float(y)} for x, y in zip(x_data, y_data)],
        }

    if m == "distribution":
        p = params or {}
        d = (dist or "normal").lower()
        if d == "normal":
            mu = float(p.get("mu", 0))
            sigma = float(p.get("sigma", 1))
            if sigma <= 0:
                raise ValueError("Standard deviation σ must be positive.")
            x = float(p.get("x", 0))
            return {
                "mode": "distribution",
                "distribution": "Normal",
                "pdf": float(scipy_stats.norm.pdf(x, loc=mu, scale=sigma)),
                "cdf": float(scipy_stats.norm.cdf(x, loc=mu, scale=sigma)),
                "sf": float(scipy_stats.norm.sf(x, loc=mu, scale=sigma)),
            }
        if d == "binomial":
            n_val = int(p.get("n", 10))
            prob = float(p.get("p", 0.5))
            k = int(p.get("k", 5))
            if not (0 <= prob <= 1) or n_val < 0:
                raise ValueError("Invalid binomial parameters (require n >= 0 and 0 <= p <= 1).")
            return {
                "mode": "distribution",
                "distribution": "Binomial",
                "pmf": float(scipy_stats.binom.pmf(k, n_val, prob)),
                "cdf": float(scipy_stats.binom.cdf(k, n_val, prob)),
                "mean": n_val * prob,
                "variance": n_val * prob * (1 - prob),
            }
        if d == "poisson":
            lam = float(p.get("lambda", 3))
            k = int(p.get("k", 3))
            if lam <= 0 or k < 0:
                raise ValueError("Require λ > 0 and k >= 0.")
            return {
                "mode": "distribution",
                "distribution": "Poisson",
                "pmf": float(scipy_stats.poisson.pmf(k, lam)),
                "cdf": float(scipy_stats.poisson.cdf(k, lam)),
                "mean": lam,
                "variance": lam,
            }
        raise ValueError(f"Unsupported distribution: {dist}")

    raise ValueError(f"Unsupported statistics mode: {mode}")


def compute_programmer(
    operation: str,
    value: str = "0",
    base: int = 10,
    target_base: int = 16,
    b_value: str | None = None,
    modulus: str | None = None,
    bit_width: int = 32,
) -> dict[str, Any]:
    """Programmer base conversions, bitwise operations, and number theory."""
    op = operation.lower().strip()

    if op == "convert":
        num = int(value.strip(), base)
        mask = (1 << bit_width) - 1
        unsigned = num & mask
        sign_bit = 1 << (bit_width - 1)
        signed = unsigned - (1 << bit_width) if (unsigned & sign_bit) else unsigned
        # Arbitrary base conversion
        digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if num == 0:
            custom = "0"
        else:
            neg = num < 0
            n_abs = abs(num)
            chars = []
            while n_abs:
                chars.append(digits[n_abs % target_base])
                n_abs //= target_base
            custom = ("-" if neg else "") + "".join(reversed(chars))
        return {
            "decimal": str(num),
            "hex": hex(unsigned).upper().replace("0X", "0x"),
            "octal": oct(unsigned),
            "binary": bin(unsigned)[2:].zfill(min(bit_width, 64)),
            "signed": str(signed),
            "unsigned": str(unsigned),
            "custom_base": custom,
            "target_base": target_base,
        }

    if op in {"and", "or", "xor", "not", "shl", "shr"}:
        a = int(value.strip(), base)
        mask = (1 << bit_width) - 1
        if op == "not":
            res = (~a) & mask
        else:
            b = int((b_value or "0").strip(), base)
            if op == "and":
                res = (a & b) & mask
            elif op == "or":
                res = (a | b) & mask
            elif op == "xor":
                res = (a ^ b) & mask
            elif op == "shl":
                res = (a << b) & mask
            else:
                res = (a & mask) >> b
        return compute_programmer("convert", str(res), 10, target_base, bit_width=bit_width)

    if op == "number_theory":
        n = int(value.strip(), 10)
        is_prime = sp.isprime(n)
        factors = sp.factorint(abs(n)) if abs(n) > 1 else {abs(n): 1}
        factor_str = " × ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(factors.items()))
        divs = sp.divisors(abs(n)) if 0 < abs(n) <= 10**9 else []
        totient = int(sp.totient(abs(n))) if n > 0 else 0
        out: dict[str, Any] = {
            "n": n,
            "is_prime": bool(is_prime),
            "factorization": factor_str,
            "factors": {str(k): int(v) for k, v in factors.items()},
            "totient": totient,
            "divisors": [int(d) for d in divs[:100]],
        }
        if b_value and b_value.strip():
            m = int(b_value.strip(), 10)
            out["gcd"] = int(math.gcd(n, m))
            out["lcm"] = int(math.lcm(n, m))
            if modulus and modulus.strip():
                mod_n = int(modulus.strip(), 10)
                out["pow_mod"] = pow(n, m, mod_n)
                try:
                    out["mod_inverse"] = pow(n, -1, mod_n)
                except ValueError:
                    out["mod_inverse"] = None
        return out

    raise ValueError(f"Unsupported programmer operation: {operation}")


UNIT_FACTORS: dict[str, dict[str, float]] = {
    "length": {
        "m": 1.0,
        "km": 1000.0,
        "cm": 0.01,
        "mm": 0.001,
        "um": 1e-6,
        "nm": 1e-9,
        "mi": 1609.344,
        "yd": 0.9144,
        "ft": 0.3048,
        "in": 0.0254,
        "nmi": 1852.0,
    },
    "mass": {
        "kg": 1.0,
        "g": 0.001,
        "mg": 1e-6,
        "t": 1000.0,
        "lb": 0.45359237,
        "oz": 0.028349523125,
        "st": 6.35029318,
    },
    "time": {
        "s": 1.0,
        "ms": 0.001,
        "us": 1e-6,
        "min": 60.0,
        "h": 3600.0,
        "day": 86400.0,
        "week": 604800.0,
        "year": 31557600.0,
    },
    "area": {
        "m2": 1.0,
        "km2": 1e6,
        "cm2": 1e-4,
        "ha": 10000.0,
        "acre": 4046.8564224,
        "ft2": 0.09290304,
        "in2": 0.00064516,
        "mi2": 2589988.110336,
    },
    "volume": {
        "L": 1.0,
        "mL": 0.001,
        "m3": 1000.0,
        "gal_us": 3.785411784,
        "qt_us": 0.946352946,
        "pt_us": 0.473176473,
        "cup_us": 0.2365882365,
        "fl_oz": 0.0295735295625,
    },
    "speed": {
        "m/s": 1.0,
        "km/h": 1.0 / 3.6,
        "mph": 0.44704,
        "knot": 0.5144444444,
        "ft/s": 0.3048,
    },
    "data": {
        "B": 1.0,
        "KB": 1024.0,
        "MB": 1024.0**2,
        "GB": 1024.0**3,
        "TB": 1024.0**4,
        "PB": 1024.0**5,
        "bit": 0.125,
    },
    "energy": {
        "J": 1.0,
        "kJ": 1000.0,
        "cal": 4.184,
        "kcal": 4184.0,
        "Wh": 3600.0,
        "kWh": 3.6e6,
        "eV": 1.602176634e-19,
        "BTU": 1055.05585262,
    },
    "power": {
        "W": 1.0,
        "kW": 1000.0,
        "MW": 1e6,
        "hp": 745.699871582,
    },
    "pressure": {
        "Pa": 1.0,
        "kPa": 1000.0,
        "bar": 100000.0,
        "atm": 101325.0,
        "psi": 6894.75729317,
        "mmHg": 133.322387415,
    },
    "angle": {
        "deg": 1.0,
        "rad": 180.0 / math.pi,
        "grad": 0.9,
        "turn": 360.0,
    },
}


def convert_unit(category: str, value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    """Convert between physical units across 12 categories including temperature."""
    cat = category.lower().strip()
    if cat == "temperature":
        u_from = from_unit.upper()
        u_to = to_unit.upper()
        # Convert to Celsius first
        if u_from == "C":
            c = value
        elif u_from == "F":
            c = (value - 32.0) * 5.0 / 9.0
        elif u_from == "K":
            c = value - 273.15
        else:
            raise ValueError(f"Unknown temperature unit: {from_unit}")

        if u_to == "C":
            out = c
        elif u_to == "F":
            out = c * 9.0 / 5.0 + 32.0
        elif u_to == "K":
            out = c + 273.15
        else:
            raise ValueError(f"Unknown temperature unit: {to_unit}")
        return {"value": value, "from": from_unit, "to": to_unit, "result": out}

    if cat not in UNIT_FACTORS:
        raise ValueError(f"Unknown unit category: {category}")
    units = UNIT_FACTORS[cat]
    if from_unit not in units or to_unit not in units:
        raise ValueError(f"Invalid units for {category}: {from_unit} -> {to_unit}")
    base_val = value * units[from_unit]
    result = base_val / units[to_unit]
    return {"value": value, "from": from_unit, "to": to_unit, "result": result}


def compute_finance(mode: str, params: dict[str, float]) -> dict[str, Any]:
    """Financial calculations: compound interest, loan/EMI, SIP/annuity, CAGR."""
    m = mode.lower().strip()
    if m == "compound":
        p = float(params["principal"])
        r = float(params["rate"]) / 100.0
        t = float(params["years"])
        n = float(params.get("compounds_per_year", 12))
        amount = p * ((1 + r / n) ** (n * t))
        return {
            "final_amount": amount,
            "total_interest": amount - p,
            "principal": p,
        }
    if m == "loan":
        p = float(params["principal"])
        annual_r = float(params["rate"]) / 100.0
        years = float(params["years"])
        months = int(round(years * 12))
        if months <= 0:
            raise ValueError("Loan term must be positive.")
        mr = annual_r / 12.0
        if mr == 0:
            emi = p / months
        else:
            emi = p * mr * ((1 + mr) ** months) / (((1 + mr) ** months) - 1)
        total_payment = emi * months
        return {
            "monthly_payment": emi,
            "total_payment": total_payment,
            "total_interest": total_payment - p,
            "months": months,
        }
    if m == "cagr":
        start = float(params["start_value"])
        end = float(params["end_value"])
        years = float(params["years"])
        if start <= 0 or years <= 0:
            raise ValueError("Start value and years must be positive.")
        cagr = ((end / start) ** (1.0 / years) - 1.0) * 100.0
        return {
            "cagr_percent": cagr,
            "total_return_percent": ((end - start) / start) * 100.0,
            "absolute_gain": end - start,
        }
    raise ValueError(f"Unsupported finance mode: {mode}")


def sample_graph(
    expressions: list[str],
    x_min: float = -10.0,
    x_max: float = 10.0,
    samples: int = 400,
    angle_mode: str = "rad",
) -> dict[str, Any]:
    """Evaluate 2D functions over [x_min, x_max] for interactive plotting."""
    if x_max <= x_min:
        raise ValueError("x_max must be greater than x_min.")
    xs = np.linspace(x_min, x_max, max(50, min(1500, samples)))
    x_sym = sp.Symbol("x")
    series_list = []

    for expr_s in expressions:
        if not expr_s.strip():
            continue
        raw = expr_s.strip()
        if raw.lower().startswith("y="):
            raw = raw[2:].strip()
        elif raw.lower().startswith("f(x)="):
            raw = raw[5:].strip()
        elif "=" in raw:
            lhs_s, rhs_s = raw.split("=", 1)
            raw = f"({lhs_s}) - ({rhs_s})"

        parsed = safe_parse(raw, angle_mode=angle_mode, extra_symbols={"x"})
        fn = sp.lambdify(x_sym, parsed, modules=["numpy"])

        ys: list[float | None] = []
        y_range_span = max(10.0, (x_max - x_min) * 5.0)
        for xv in xs:
            try:
                yv = fn(float(xv))
                if isinstance(yv, complex) or np.iscomplexobj(yv):
                    if abs(np.imag(yv)) < 1e-8:
                        yv = float(np.real(yv))
                    else:
                        ys.append(None)
                        continue
                yv_f = float(yv)
                if not math.isfinite(yv_f) or abs(yv_f) > 1e6 * y_range_span:
                    ys.append(None)
                else:
                    ys.append(yv_f)
            except Exception:
                ys.append(None)

        # Find approximate roots by sign change
        roots: list[float] = []
        for idx in range(len(xs) - 1):
            y1, y2 = ys[idx], ys[idx + 1]
            if y1 is not None and y2 is not None:
                if y1 == 0:
                    roots.append(round(float(xs[idx]), 4))
                elif y1 * y2 < 0:
                    try:
                        r = sp.nsolve(parsed, x_sym, float((xs[idx] + xs[idx + 1]) / 2))
                        rf = float(sp.re(r))
                        if x_min <= rf <= x_max and (not roots or abs(rf - roots[-1]) > 1e-3):
                            roots.append(round(rf, 5))
                    except Exception:
                        pass

        series_list.append(
            {
                "expression": expr_s,
                "latex": sp.latex(parsed),
                "x": xs.tolist(),
                "y": ys,
                "roots": roots[:12],
            }
        )

    return {"x_min": x_min, "x_max": x_max, "series": series_list}
