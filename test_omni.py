"""Unit and integration tests for OmniCalc math engine, OCR solver, and FastAPI endpoints."""

from __future__ import annotations

import io
from PIL import Image, ImageDraw, ImageFont

import app as omni_app
import math_engine
import ocr_engine


def _make_png(draw_fn, bg="white", size=(700, 180)) -> bytes:
    img = Image.new("RGB", size, bg)
    draw_fn(ImageDraw.Draw(img))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_math_engine() -> None:
    r1 = math_engine.evaluate_expression("sin(30) + 2^3", angle_mode="deg")
    assert abs(float(r1["numeric"]) - 8.5) < 1e-9

    r2 = math_engine.solve_equation("2x + y = 10; x - y = 2")
    assert "x = 4" in r2["exact"] and "y = 2" in r2["exact"]

    r3 = math_engine.compute_calculus("integral", "x * sin(x)", "x", lower="0", upper="pi")
    assert r3["exact"] == "pi"

    r4 = math_engine.compute_calculus("ode", "y'' + 4*y = 0", "x")
    assert "sin(2*x)" in r4["exact"] and "cos(2*x)" in r4["exact"]

    r5 = math_engine.compute_matrix("det", [[2, 1], [1, 3]])
    assert r5["scalar"] == "5"

    r6 = math_engine.compute_statistics("descriptive", data=[10, 20, 30])
    assert abs(r6["mean"] - 20.0) < 1e-9

    r7 = math_engine.compute_programmer("number_theory", value="360", b_value="48", modulus="1000000007")
    assert r7["gcd"] == 24

    r8 = math_engine.convert_unit("temperature", 100, "C", "F")
    assert abs(r8["result"] - 212.0) < 1e-9

    r9 = math_engine.compute_finance("compound", {"principal": 1000, "rate": 10, "years": 2, "compounds_per_year": 1})
    assert abs(r9["final_amount"] - 1210.0) < 1e-9

    r10 = math_engine.sample_graph(["x^2 - 4"], x_min=-5, x_max=5)
    assert len(r10["series"][0]["roots"]) == 2
    print("Math engine tests: ALL PASSED")


def test_ocr_and_solve() -> None:
    f_big = ImageFont.truetype("arial.ttf", 48)
    f_sup = ImageFont.truetype("arial.ttf", 28)

    # 1. Linear equation
    b1 = _make_png(lambda d: d.text((60, 60), "2x + 5 = 15", fill="black", font=f_big))
    o1 = ocr_engine.recognize_and_solve(b1)
    print("OCR 1:", o1["recognized_text"], "->", o1["solution"]["exact"] if o1["solution"] else o1["solve_error"])
    assert o1["solution"] and "x = 5" in o1["solution"]["exact"]

    # 2. Quadratic with superscript
    def draw_quad(d: ImageDraw.ImageDraw) -> None:
        d.text((60, 70), "x", fill="black", font=f_big)
        d.text((88, 46), "2", fill="black", font=f_sup)
        d.text((112, 70), "- 5x + 6 = 0", fill="black", font=f_big)

    b2 = _make_png(draw_quad)
    o2 = ocr_engine.recognize_and_solve(b2)
    print("OCR 2:", o2["recognized_text"], "->", o2["solution"]["exact"] if o2["solution"] else o2["solve_error"])
    assert o2["solution"] and "x = 2" in o2["solution"]["exact"] and "x = 3" in o2["solution"]["exact"]

    # 3. Stacked fraction
    def draw_frac(d: ImageDraw.ImageDraw) -> None:
        d.text((130, 25), "3x + 1", fill="black", font=f_big)
        d.rectangle((110, 84, 300, 88), fill="black")
        d.text((192, 100), "2", fill="black", font=f_big)
        d.text((320, 62), "= 7", fill="black", font=f_big)

    b3 = _make_png(draw_frac)
    o3 = ocr_engine.recognize_and_solve(b3)
    print("OCR 3:", o3["recognized_text"], "->", o3["solution"]["exact"] if o3["solution"] else o3["solve_error"])
    assert o3["solution"] and "x = 13/3" in o3["solution"]["exact"]

    # 4. Dark mode screenshot
    b4 = _make_png(lambda d: d.text((60, 60), "3x - 9 = 12", fill="white", font=f_big), bg="#111827")
    o4 = ocr_engine.recognize_and_solve(b4)
    print("OCR 4 (dark):", o4["recognized_text"], "->", o4["solution"]["exact"] if o4["solution"] else o4["solve_error"])
    assert o4["solution"] and "x = 7" in o4["solution"]["exact"]

    # 5. Multi-line system of equations
    b5 = _make_png(
        lambda d: (
            d.text((60, 30), "x + y = 10", fill="black", font=f_big),
            d.text((60, 110), "2x - y = 2", fill="black", font=f_big),
        ),
        size=(700, 220),
    )
    o5 = ocr_engine.recognize_and_solve(b5)
    print("OCR 5 (system):", o5["recognized_text"], "->", o5["solution"]["exact"] if o5["solution"] else o5["solve_error"])
    assert o5["solution"] and "x = 4" in o5["solution"]["exact"] and "y = 6" in o5["solution"]["exact"]
    print("OCR + Solve tests: ALL PASSED")


def test_api_endpoints() -> None:
    import base64
    from fastapi import UploadFile

    assert omni_app.serve_index().path.name == "index.html"
    assert omni_app.health()["status"] == "ok"

    calc_res = omni_app.api_calculate(omni_app.CalculateRequest(expression="nCr(5, 2) + 3!", angle_mode="rad"))
    assert calc_res["numeric"] == "16"

    solve_res = omni_app.api_solve(omni_app.SolveRequest(equation="x^2 - 9 = 0", angle_mode="rad"))
    assert "x = -3" in solve_res["exact"] and "x = 3" in solve_res["exact"]

    f_big = ImageFont.truetype("arial.ttf", 48)
    b = _make_png(lambda d: d.text((60, 60), "4x - 8 = 12", fill="black", font=f_big))
    upload = UploadFile(file=io.BytesIO(b), filename="eq.png")
    data = omni_app.api_ocr_solve(file=upload, angle_mode="rad", vision_provider=None, vision_api_key=None)
    print("API /api/ocr-solve:", data["recognized_text"], "->", data["solution"]["exact"])
    assert "x = 5" in data["solution"]["exact"]

    b64 = "data:image/png;base64," + base64.b64encode(b).decode("ascii")
    data2 = omni_app.api_ocr_solve_base64(omni_app.OcrBase64Request(image_base64=b64, angle_mode="rad"))
    assert "x = 5" in data2["solution"]["exact"]
    print("API endpoint tests: ALL PASSED")


if __name__ == "__main__":
    test_math_engine()
    test_ocr_and_solve()
    test_api_endpoints()
