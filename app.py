"""
OmniCalc FastAPI Backend
Serves all calculator APIs, image equation OCR & solver, and static web frontend.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import math_engine
import ocr_engine

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="OmniCalc API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CalculateRequest(BaseModel):
    expression: str
    angle_mode: str = "rad"


class SolveRequest(BaseModel):
    equation: str
    variable: str | None = None
    action: str = "solve"
    angle_mode: str = "rad"


class CalculusRequest(BaseModel):
    operation: str
    expression: str
    variable: str = "x"
    order: int = 1
    lower: str | None = None
    upper: str | None = None
    point: str | None = None
    direction: str = "+-"
    angle_mode: str = "rad"


class MatrixRequest(BaseModel):
    operation: str
    matrix_a: list[list[Any]]
    matrix_b: list[list[Any]] | None = None
    vector_b: list[Any] | None = None


class StatsRequest(BaseModel):
    mode: str
    data: list[float] | None = None
    x_data: list[float] | None = None
    y_data: list[float] | None = None
    dist: str | None = None
    params: dict[str, float] | None = None


class ProgrammerRequest(BaseModel):
    operation: str
    value: str = "0"
    base: int = 10
    target_base: int = 16
    b_value: str | None = None
    modulus: str | None = None
    bit_width: int = 32


class UnitConvertRequest(BaseModel):
    category: str
    value: float
    from_unit: str
    to_unit: str


class FinanceRequest(BaseModel):
    mode: str
    params: dict[str, float]


class GraphRequest(BaseModel):
    expressions: list[str]
    x_min: float = -10.0
    x_max: float = 10.0
    samples: int = 400
    angle_mode: str = "rad"


class OcrBase64Request(BaseModel):
    image_base64: str
    angle_mode: str = "rad"
    vision_provider: str | None = None
    vision_api_key: str | None = None


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/calculate")
def api_calculate(req: CalculateRequest) -> dict[str, Any]:
    try:
        return math_engine.evaluate_expression(req.expression, angle_mode=req.angle_mode)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/solve")
def api_solve(req: SolveRequest) -> dict[str, Any]:
    try:
        return math_engine.solve_equation(
            req.equation,
            variable=req.variable,
            action=req.action,
            angle_mode=req.angle_mode,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/calculus")
def api_calculus(req: CalculusRequest) -> dict[str, Any]:
    try:
        return math_engine.compute_calculus(
            operation=req.operation,
            expr_str=req.expression,
            variable=req.variable,
            order=req.order,
            lower=req.lower,
            upper=req.upper,
            point=req.point,
            direction=req.direction,
            angle_mode=req.angle_mode,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/matrix")
def api_matrix(req: MatrixRequest) -> dict[str, Any]:
    try:
        return math_engine.compute_matrix(
            operation=req.operation,
            matrix_a=req.matrix_a,
            matrix_b=req.matrix_b,
            vector_b=req.vector_b,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/stats")
def api_stats(req: StatsRequest) -> dict[str, Any]:
    try:
        return math_engine.compute_statistics(
            mode=req.mode,
            data=req.data,
            x_data=req.x_data,
            y_data=req.y_data,
            dist=req.dist,
            params=req.params,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/programmer")
def api_programmer(req: ProgrammerRequest) -> dict[str, Any]:
    try:
        return math_engine.compute_programmer(
            operation=req.operation,
            value=req.value,
            base=req.base,
            target_base=req.target_base,
            b_value=req.b_value,
            modulus=req.modulus,
            bit_width=req.bit_width,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/units")
def api_units() -> dict[str, list[str]]:
    catalog = {cat: list(units.keys()) for cat, units in math_engine.UNIT_FACTORS.items()}
    catalog["temperature"] = ["C", "F", "K"]
    return catalog


@app.post("/api/convert")
def api_convert(req: UnitConvertRequest) -> dict[str, Any]:
    try:
        return math_engine.convert_unit(req.category, req.value, req.from_unit, req.to_unit)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/finance")
def api_finance(req: FinanceRequest) -> dict[str, Any]:
    try:
        return math_engine.compute_finance(req.mode, req.params)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/graph")
def api_graph(req: GraphRequest) -> dict[str, Any]:
    try:
        return math_engine.sample_graph(
            expressions=req.expressions,
            x_min=req.x_min,
            x_max=req.x_max,
            samples=req.samples,
            angle_mode=req.angle_mode,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/ocr-solve")
def api_ocr_solve(
    file: UploadFile = File(...),
    angle_mode: str = Form("rad"),
    vision_provider: str | None = Form(None),
    vision_api_key: str | None = Form(None),
) -> dict[str, Any]:
    try:
        image_bytes = file.file.read()
        if not image_bytes:
            raise ValueError("Uploaded image file is empty.")
        return ocr_engine.recognize_and_solve(
            image_bytes=image_bytes,
            angle_mode=angle_mode,
            vision_provider=vision_provider,
            vision_api_key=vision_api_key,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/ocr-solve-base64")
def api_ocr_solve_base64(req: OcrBase64Request) -> dict[str, Any]:
    try:
        raw = req.image_base64.strip()
        if "," in raw and raw.startswith("data:"):
            raw = raw.split(",", 1)[1]
        image_bytes = base64.b64decode(raw)
        if not image_bytes:
            raise ValueError("Image payload is empty.")
        return ocr_engine.recognize_and_solve(
            image_bytes=image_bytes,
            angle_mode=req.angle_mode,
            vision_provider=req.vision_provider,
            vision_api_key=req.vision_api_key,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
