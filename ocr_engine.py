"""
OmniCalc Image Equation OCR & Structural Math Parser
Combines OpenCV adaptive preprocessing, layout geometry (fractions, '=', superscripts),
and the local PyTorch MathSymbolCNN, plus optional AI Vision API support.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
import torch
from PIL import Image

import math_engine
from train_math_cnn import CLASSES, MODEL_PATH, MathSymbolCNN, normalize_glyph

BASE_DIR = Path(__file__).resolve().parent
WINRT_SCRIPT = BASE_DIR / "winrt_ocr.ps1"

_MODEL: MathSymbolCNN | None = None
_IDX_TO_CLASS: list[str] = CLASSES


def get_model() -> MathSymbolCNN:
    global _MODEL, _IDX_TO_CLASS
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise RuntimeError("Math OCR model weights (math_cnn.pt) not found. Run train_math_cnn.py first.")
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        classes = ckpt.get("classes", CLASSES)
        _IDX_TO_CLASS = list(classes)
        model = MathSymbolCNN(len(_IDX_TO_CLASS))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _MODEL = model
    return _MODEL


@dataclass
class Component:
    x: int
    y: int
    w: int
    h: int
    area: int
    cx: float
    cy: float
    forced_label: str | None = None
    sub_expr: str | None = None


def _decode_image_to_gray(image_bytes: bytes) -> np.ndarray:
    """Decode raw bytes (handling alpha transparency on white background) to grayscale."""
    pil_img = Image.open(io.BytesIO(image_bytes))
    if pil_img.mode in ("RGBA", "LA") or ("transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(bg, rgba).convert("L")
        return np.array(composited)
    return np.array(pil_img.convert("L"))


def preprocess_for_math(image_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """
    Produce a clean binary foreground mask (255 = ink, 0 = background)
    and a clean black-on-white preview image.
    """
    gray = _decode_image_to_gray(image_bytes)
    h, w = gray.shape[:2]

    # Scale to comfortable working resolution
    if max(h, w) > 1600:
        scale = 1600.0 / max(h, w)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    elif h < 140:
        scale = max(2.0, 180.0 / max(h, 1))
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    # Auto-invert dark-mode screenshots (dark background, light text)
    border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.median(border_pixels) < 120 or np.median(gray) < 120:
        gray = 255 - gray

    # Normalize uneven illumination (camera photos of paper/whiteboard)
    bg_est = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(15, min(gray.shape) // 12))
    # Divide to flatten lighting while keeping contrast
    norm = cv2.divide(gray, np.maximum(bg_est, 1), scale=255)

    # Otsu threshold to get foreground ink = 255
    _, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Fallback if Otsu over-filled background on very low-contrast empty region
    fg_ratio = float(np.mean(binary > 0))
    if fg_ratio > 0.65:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12
        )

    # Remove tiny 1-3px isolated specks
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area >= 6 or (cw >= 3 and ch >= 3):
            cleaned[labels == lbl] = 255

    # Pad border
    cleaned = cv2.copyMakeBorder(cleaned, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=0)
    preview = 255 - cleaned
    return cleaned, preview


def _extract_components(mask: np.ndarray) -> list[Component]:
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps: list[Component] = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 5:
            continue
        comps.append(Component(x=x, y=y, w=w, h=h, area=area, cx=float(centroids[lbl][0]), cy=float(centroids[lbl][1])))
    return comps


def _split_into_lines(mask: np.ndarray) -> list[tuple[int, int]]:
    """Split a binary mask into vertical line bands (y0, y1)."""
    row_sum = np.sum(mask > 0, axis=1)
    h = mask.shape[0]
    in_band = False
    bands: list[tuple[int, int]] = []
    start = 0
    for y in range(h):
        if row_sum[y] > 0 and not in_band:
            in_band = True
            start = y
        elif row_sum[y] == 0 and in_band:
            in_band = False
            if y - start >= 4:
                bands.append((start, y))
    if in_band and h - start >= 4:
        bands.append((start, h))

    if len(bands) <= 1:
        return bands

    # Merge bands separated by small vertical gaps (e.g. dot of 'i', '=', or fraction components)
    heights = [b[1] - b[0] for b in bands]
    median_h = float(np.median(heights)) if heights else 20.0
    merged: list[tuple[int, int]] = [bands[0]]
    for y0, y1 in bands[1:]:
        prev0, prev1 = merged[-1]
        gap = y0 - prev1
        # Small bands (dots, minus/fraction bars) or small gaps belong to same line
        if gap < max(8.0, 0.42 * median_h) or (y1 - y0) < 0.32 * median_h or (prev1 - prev0) < 0.32 * median_h:
            merged[-1] = (prev0, y1)
        else:
            merged.append((y0, y1))
    return merged


def _classify_crops(mask: np.ndarray, comps: list[Component]) -> list[tuple[str, float, list[tuple[str, float]]]]:
    """Run batch CNN inference on component bounding boxes."""
    if not comps:
        return []
    model = get_model()
    tensors = []
    for c in comps:
        crop = mask[c.y : c.y + c.h, c.x : c.x + c.w]
        norm = normalize_glyph(crop, 28)
        tensors.append(norm)
    batch = torch.from_numpy(np.stack(tensors, axis=0)[:, None, :, :])
    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1).numpy()

    results: list[tuple[str, float, list[tuple[str, float]]]] = []
    for row in probs:
        top_idx = np.argsort(-row)[:4]
        top_list = [(_IDX_TO_CLASS[i], float(row[i])) for i in top_idx]
        results.append((top_list[0][0], top_list[0][1], top_list))
    return results


def _merge_structural_groups(comps: list[Component], line_h: float) -> list[Component]:
    """
    Merge multi-part symbols before classification:
    - '=' (two stacked horizontal bars)
    - '÷' (bar with dot above and below)
    - 'i' / 'j' (dot over vertical stem)
    """
    used = [False] * len(comps)
    out: list[Component] = []
    comps = sorted(comps, key=lambda c: (c.x, c.y))

    for i, c in enumerate(comps):
        if used[i]:
            continue

        is_flat_bar = c.w >= 2.2 * c.h and c.h <= 0.35 * line_h
        if is_flat_bar:
            # Look for another flat bar directly above or below with matching x span -> '='
            best_j = -1
            for j, d in enumerate(comps):
                if i == j or used[j]:
                    continue
                d_flat = d.w >= 2.0 * d.h and d.h <= 0.35 * line_h
                if not d_flat:
                    continue
                x_overlap = min(c.x + c.w, d.x + d.w) - max(c.x, d.x)
                width_ratio = min(c.w, d.w) / max(c.w, d.w, 1)
                v_dist = abs(c.cy - d.cy)
                if x_overlap > 0.5 * min(c.w, d.w) and width_ratio >= 0.55 and v_dist <= 1.3 * max(c.w, d.w):
                    best_j = j
                    break
            if best_j != -1:
                d = comps[best_j]
                used[i] = True
                used[best_j] = True
                nx = min(c.x, d.x)
                ny = min(c.y, d.y)
                nx2 = max(c.x + c.w, d.x + d.w)
                ny2 = max(c.y + c.h, d.y + d.h)
                out.append(
                    Component(
                        x=nx,
                        y=ny,
                        w=nx2 - nx,
                        h=ny2 - ny,
                        area=c.area + d.area,
                        cx=(nx + nx2) / 2.0,
                        cy=(ny + ny2) / 2.0,
                        forced_label="=",
                    )
                )
                continue

            # Check for '÷' (dots above and below a flat bar)
            dots_above = [
                j for j, d in enumerate(comps)
                if j != i and not used[j]
                and d.w < 0.45 * c.w and d.h < 0.35 * line_h
                and abs(d.cx - c.cx) < 0.45 * c.w
                and 0 < (c.y - (d.y + d.h)) < 0.55 * line_h
            ]
            dots_below = [
                j for j, d in enumerate(comps)
                if j != i and not used[j]
                and d.w < 0.45 * c.w and d.h < 0.35 * line_h
                and abs(d.cx - c.cx) < 0.45 * c.w
                and 0 < (d.y - (c.y + c.h)) < 0.55 * line_h
            ]
            if dots_above and dots_below:
                used[i] = True
                used[dots_above[0]] = True
                used[dots_below[0]] = True
                out.append(
                    Component(
                        x=c.x, y=c.y, w=c.w, h=c.h, area=c.area, cx=c.cx, cy=c.cy, forced_label="/"
                    )
                )
                continue

        # Check for dot of 'i' / 'j'
        is_dot = c.w <= 0.35 * line_h and c.h <= 0.35 * line_h
        if is_dot:
            stem_idx = -1
            for j, d in enumerate(comps):
                if i == j or used[j]:
                    continue
                if d.h >= 0.4 * line_h and d.y > c.y and abs(d.cx - c.cx) <= max(6.0, 0.7 * d.w):
                    if d.y - (c.y + c.h) <= 0.45 * line_h:
                        stem_idx = j
                        break
            if stem_idx != -1:
                d = comps[stem_idx]
                used[i] = True
                used[stem_idx] = True
                nx = min(c.x, d.x)
                ny = min(c.y, d.y)
                nx2 = max(c.x + c.w, d.x + d.w)
                ny2 = max(c.y + c.h, d.y + d.h)
                out.append(
                    Component(
                        x=nx,
                        y=ny,
                        w=nx2 - nx,
                        h=ny2 - ny,
                        area=c.area + d.area,
                        cx=(nx + nx2) / 2.0,
                        cy=(ny + ny2) / 2.0,
                    )
                )
                continue

        used[i] = True
        out.append(c)

    return sorted(out, key=lambda c: c.x)


def _parse_region(mask: np.ndarray, depth: int = 0) -> tuple[str, float]:
    """Recursively parse a binary math region (handles stacked fractions, superscripts, and glyphs)."""
    comps = _extract_components(mask)
    if not comps:
        return "", 0.0

    heights = [c.h for c in comps if c.h >= 6]
    line_h = float(np.median(heights)) if heights else float(max(c.h for c in comps))

    # Detect stacked fraction bars (wide flat bar with non-trivial glyphs both above and below)
    if depth < 2:
        for idx, bar in enumerate(sorted(comps, key=lambda c: -c.w)):
            if bar.w >= max(24.0, 2.8 * bar.h) and bar.h <= max(12.0, 0.28 * line_h):
                above = [
                    c for c in comps
                    if c is not bar and (c.y + c.h) <= bar.y + 2
                    and (min(c.x + c.w, bar.x + bar.w) - max(c.x, bar.x)) > 0.25 * min(c.w, bar.w)
                ]
                below = [
                    c for c in comps
                    if c is not bar and c.y >= (bar.y + bar.h) - 2
                    and (min(c.x + c.w, bar.x + bar.w) - max(c.x, bar.x)) > 0.25 * min(c.w, bar.w)
                ]
                # Ensure above & below aren't just dots of '÷'
                if above and below and (max(c.h for c in above) > 0.35 * line_h or len(above) > 1 or max(c.h for c in below) > 0.35 * line_h or len(below) > 1):
                    # Split horizontally around fraction bar: [left] + (num)/(den) + [right]
                    left_mask = np.zeros_like(mask)
                    right_mask = np.zeros_like(mask)
                    num_mask = np.zeros_like(mask)
                    den_mask = np.zeros_like(mask)

                    for c in comps:
                        if c is bar:
                            continue
                        if c in above:
                            num_mask[c.y : c.y + c.h, c.x : c.x + c.w] = mask[c.y : c.y + c.h, c.x : c.x + c.w]
                        elif c in below:
                            den_mask[c.y : c.y + c.h, c.x : c.x + c.w] = mask[c.y : c.y + c.h, c.x : c.x + c.w]
                        elif c.cx < bar.x:
                            left_mask[c.y : c.y + c.h, c.x : c.x + c.w] = mask[c.y : c.y + c.h, c.x : c.x + c.w]
                        else:
                            right_mask[c.y : c.y + c.h, c.x : c.x + c.w] = mask[c.y : c.y + c.h, c.x : c.x + c.w]

                    left_txt, c1 = _parse_region(left_mask, depth + 1)
                    num_txt, c2 = _parse_region(num_mask, depth + 1)
                    den_txt, c3 = _parse_region(den_mask, depth + 1)
                    right_txt, c4 = _parse_region(right_mask, depth + 1)
                    frac_txt = f"({num_txt})/({den_txt})"
                    confs = [c for c in (c1, c2, c3, c4) if c > 0]
                    return f"{left_txt}{frac_txt}{right_txt}".strip(), float(np.mean(confs)) if confs else 0.85

    grouped = _merge_structural_groups(comps, line_h)
    to_classify = [c for c in grouped if c.forced_label is None]
    preds = _classify_crops(mask, to_classify)

    pred_iter = iter(preds)
    tokens: list[dict[str, Any]] = []
    confs: list[float] = []

    # Recompute main baseline height from tall glyphs
    tall_hs = [c.h for c in grouped if c.h >= 0.45 * line_h]
    ref_h = float(np.median(tall_hs)) if tall_hs else line_h

    for c in grouped:
        if c.forced_label is not None:
            lbl, conf, topk = c.forced_label, 0.99, [(c.forced_label, 0.99)]
        else:
            lbl, conf, topk = next(pred_iter)
            # Geometry refinements for thin dashes and dots
            if c.w >= 2.3 * c.h and c.h <= 0.35 * ref_h:
                lbl = "-"
            elif c.w <= 0.3 * ref_h and c.h <= 0.3 * ref_h:
                lbl = "." if lbl not in {",", "."} else lbl

        confs.append(conf)
        tokens.append({"label": lbl, "conf": conf, "topk": topk, "c": c})

    # Context-aware lookalike disambiguation (0 vs o, 1 vs l, * vs x, 5 vs s)
    tokens = _disambiguate_tokens(tokens, ref_h)

    # Reconstruct string with superscript exponent detection
    out_chars: list[str] = []
    in_sup = False
    sup_buf: list[str] = []
    base_cy: float | None = None
    base_h: float | None = None

    for idx, tok in enumerate(tokens):
        lbl = tok["label"]
        c: Component = tok["c"]
        is_operator_or_eq = lbl in {"+", "-", "=", "<", ">", "(", ")", "[", "]", ",", "/"}

        if base_cy is None and lbl not in {".", ",", "-"}:
            base_cy = c.cy
            base_h = max(c.h, ref_h * 0.85)

        if (
            idx > 0
            and base_cy is not None
            and base_h is not None
            and not is_operator_or_eq
            and lbl not in {".", "^"}
            and tokens[idx - 1]["label"] not in {"+", "-", "=", "<", ">", "(", "[", "/", "^"}
            and c.h <= 0.78 * base_h
            and c.cy < base_cy - 0.24 * base_h
            and (c.y + c.h) < (base_cy + 0.12 * base_h)
        ):
            in_sup = True
            sup_buf.append(lbl)
            continue

        if in_sup:
            # Continue superscript if still elevated
            if c.cy < base_cy - 0.18 * base_h and lbl not in {"=", "<", ">"}:
                sup_buf.append(lbl)
                continue
            else:
                sup_str = "".join(sup_buf)
                out_chars.append(f"^{sup_str}" if len(sup_str) == 1 else f"^({sup_str})")
                sup_buf = []
                in_sup = False

        # Update baseline on normal-sized non-punctuation glyphs
        if c.h >= 0.72 * ref_h and lbl not in {".", ",", "-", "^"}:
            base_cy = c.cy if base_cy is None else 0.6 * base_cy + 0.4 * c.cy
            base_h = c.h if base_h is None else 0.6 * base_h + 0.4 * c.h

        if lbl != "^":  # explicit '^' can just start superscript or pass through
            out_chars.append(lbl)
        else:
            out_chars.append("^")

    if sup_buf:
        sup_str = "".join(sup_buf)
        out_chars.append(f"^{sup_str}" if len(sup_str) == 1 else f"^({sup_str})")

    text = "".join(out_chars)
    avg_conf = float(np.mean(confs)) if confs else 0.0
    return text, avg_conf


def _disambiguate_tokens(tokens: list[dict[str, Any]], ref_h: float) -> list[dict[str, Any]]:
    """Resolve common visual lookalikes using neighboring math context."""
    n = len(tokens)
    for i, tok in enumerate(tokens):
        lbl = tok["label"]
        topk = [t[0] for t in tok["topk"]]
        prev_lbl = tokens[i - 1]["label"] if i > 0 else ""
        next_lbl = tokens[i + 1]["label"] if i + 1 < n else ""

        # '×' vs 'x'
        if lbl in {"×", "x", "*"}:
            if prev_lbl.isdigit() and next_lbl.isdigit():
                tok["label"] = "*"
            elif lbl == "×":
                tok["label"] = "*"

        # 'o' vs '0'
        if lbl in {"o", "0"}:
            word_ctx = (prev_lbl in {"c", "l", "m"} or next_lbl in {"s", "g", "d", "t"})
            if word_ctx and "o" in topk:
                tok["label"] = "o"
            elif prev_lbl.isdigit() or next_lbl.isdigit() or prev_lbl in {"=", "+", "-", "*", "/"}:
                if "0" in topk:
                    tok["label"] = "0"

        # 'l' vs '1' vs 'i'
        if lbl in {"l", "1", "i"}:
            if prev_lbl == "s" and next_lbl == "n":
                tok["label"] = "i"
            elif prev_lbl == "l" and next_lbl == "m":
                tok["label"] = "i"
            elif next_lbl in {"o", "n", "i"} and lbl in {"1", "l"}:
                tok["label"] = "l"
            elif (prev_lbl.isdigit() or next_lbl.isdigit() or prev_lbl in {"=", "+", "-", "*", "/", "^"}) and next_lbl not in {"o", "n"}:
                if "1" in topk:
                    tok["label"] = "1"

        # '5' vs 's'
        if lbl == "5" and next_lbl == "i":
            tok["label"] = "s"

        # 'z' vs '2' when preceded by digit
        if lbl == "z" and prev_lbl.isdigit() and "2" in topk:
            tok["label"] = "2"

    return tokens


def postprocess_math_text(raw: str) -> str:
    """Clean spacing, function calls, and math operator syntax."""
    s = raw.strip()
    if not s:
        return ""
    s = s.replace("×", "*").replace("÷", "/").replace("√", "sqrt")
    # Fix common function recognitions like `sinx` -> `sin(x)` or `logx` -> `log(x)`
    for fn in ("sin", "cos", "tan", "csc", "sec", "cot", "log", "ln", "sqrt", "exp", "abs"):
        s = re.sub(rf"\b{fn}([a-zA-Z0-9])", rf"{fn}(\1)", s)
    # Remove duplicate spaces around operators
    s = re.sub(r"\s*([=+\-*/<>])\s*", r" \1 ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Fix unary minus spacing at start or after `=`, `(`
    s = re.sub(r"(^|[=(,]\s*)- ", r"\1-", s)
    return s


def _winrt_text_hint(image_bytes: bytes) -> str:
    """Optional fast Windows OCR pass solely to detect instruction keywords (e.g. derivative, integral)."""
    if not WINRT_SCRIPT.exists():
        return ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tf.write(image_bytes)
            tmp_path = tf.name
        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(WINRT_SCRIPT),
                    "-ImagePath",
                    tmp_path,
                ],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout.strip())
                return str(data.get("text", ""))
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    except Exception:
        pass
    return ""


def _ai_vision_ocr(image_bytes: bytes, provider: str, api_key: str) -> str:
    """Optional cloud vision OCR when the user provides a Gemini or OpenAI API key."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    prompt = (
        "Extract ONLY the mathematical equation or expression from this image in clean calculator syntax "
        "(use ^ for exponents, sqrt() for roots, * for multiplication, ; to separate systems of equations). "
        "Return only the equation text, no markdown or explanation."
    )
    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": b64}},
                    ]
                }
            ]
        }
        resp = requests.post(url, json=payload, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    if provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": "gpt-4o-mini",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
            "max_tokens": 200,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    raise ValueError(f"Unsupported vision provider: {provider}")


def recognize_and_solve(
    image_bytes: bytes,
    angle_mode: str = "rad",
    vision_provider: str | None = None,
    vision_api_key: str | None = None,
) -> dict[str, Any]:
    """Recognize equation(s) from an uploaded image and solve them automatically."""
    cleaned_mask, preview_img = preprocess_for_math(image_bytes)
    _, preview_buf = cv2.imencode(".png", preview_img)
    preview_b64 = "data:image/png;base64," + base64.b64encode(preview_buf.tobytes()).decode("ascii")

    engine_used = "local_cnn"
    extracted = ""
    confidence = 0.0

    # Optional AI Vision if explicitly requested with API key
    if vision_provider in {"gemini", "openai"} and vision_api_key and vision_api_key.strip():
        try:
            extracted = _ai_vision_ocr(image_bytes, vision_provider, vision_api_key.strip())
            engine_used = f"ai_vision_{vision_provider}"
            confidence = 0.97
        except Exception as exc:
            engine_used = f"local_cnn (vision fallback: {exc})"

    if not extracted:
        line_bands = _split_into_lines(cleaned_mask)
        line_texts: list[str] = []
        line_confs: list[float] = []
        for y0, y1 in line_bands:
            sub_mask = np.zeros_like(cleaned_mask)
            pad_y0 = max(0, y0 - 2)
            pad_y1 = min(cleaned_mask.shape[0], y1 + 2)
            sub_mask[pad_y0:pad_y1, :] = cleaned_mask[pad_y0:pad_y1, :]
            txt, conf = _parse_region(sub_mask)
            if txt.strip():
                line_texts.append(postprocess_math_text(txt))
                line_confs.append(conf)

        extracted = " ; ".join(line_texts)
        confidence = float(np.mean(line_confs)) if line_confs else 0.0

    # Clean markdown fences if AI Vision returned any
    extracted = re.sub(r"^```[a-z]*\s*|\s*```$", "", extracted).strip()

    solution: dict[str, Any] | None = None
    solve_error: str | None = None
    if extracted:
        try:
            if any(op in extracted for op in ("=", "<", ">", ";")):
                solution = math_engine.solve_equation(extracted, angle_mode=angle_mode)
            else:
                solution = math_engine.evaluate_expression(extracted, angle_mode=angle_mode)
        except Exception as exc:
            solve_error = str(exc)

    return {
        "recognized_text": extracted,
        "confidence": round(confidence, 3),
        "engine": engine_used,
        "preprocessed_preview": preview_b64,
        "solution": solution,
        "solve_error": solve_error,
    }
