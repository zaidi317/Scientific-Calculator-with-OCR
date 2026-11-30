(() => {
  "use strict";

  const state = {
    angleMode: "rad",
    shift: false,
    memory: 0,
    lastAns: "0",
    history: [],
    calcOp: "derivative",
    statsMode: "descriptive",
    finMode: "compound",
    graphData: null,
    graphPanY: 0,
    graphYScale: 1,
    drawStrokes: [],
    currentStroke: null,
  };

  const TAB_TITLES = {
    scientific: "Scientific Calculator",
    photo: "Picture & Drawing Equation Solver",
    algebra: "Algebra, Equations & Inequalities",
    calculus: "Calculus & Differential Equations",
    graph: "2D Interactive Function Grapher",
    matrix: "Matrix & Linear Algebra",
    stats: "Statistics & Probability",
    programmer: "Programmer & Number Theory",
    units: "Unit Converter & Finance",
  };

  const GRAPH_COLORS = ["#38bdf8", "#34d399", "#f472b6", "#fbbf24"];

  async function postJSON(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Calculation failed");
    }
    return data;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderSolutionHtml(data) {
    if (!data) return `<div class="placeholder-msg">No result.</div>`;
    const primary = data.numeric && data.exact !== data.numeric ? `${data.exact}  (≈ ${data.numeric})` : (data.exact ?? data.numeric ?? "");
    const extras = [];
    if (data.fraction) extras.push(`Fraction: ${data.fraction}`);
    if (data.polar) extras.push(`Polar: ${data.polar}`);

    let html = `<div class="sol-answer">${escapeHtml(primary)}</div>`;
    if (extras.length) {
      html += `<div class="sol-sub">${escapeHtml(extras.join("  •  "))}</div>`;
    }
    if (Array.isArray(data.steps) && data.steps.length) {
      html += data.steps
        .map(
          (st) => `
        <div class="step-item">
          <div class="step-title">${escapeHtml(st.title)}</div>
          <div class="step-body">${escapeHtml(st.text)}</div>
        </div>`
        )
        .join("");
    }
    return html;
  }

  function pushHistory(expr, result) {
    state.history.unshift({ expr, result, time: new Date().toLocaleTimeString() });
    if (state.history.length > 40) state.history.pop();
    document.getElementById("history-count").textContent = String(state.history.length);
    const list = document.getElementById("history-list");
    list.innerHTML = state.history
      .map(
        (item, idx) => `
      <div class="history-item" data-idx="${idx}">
        <div class="history-expr">${escapeHtml(item.expr)}</div>
        <div class="history-res">= ${escapeHtml(item.result)}</div>
      </div>`
      )
      .join("");
    list.querySelectorAll(".history-item").forEach((el) => {
      el.addEventListener("click", () => {
        const item = state.history[Number(el.dataset.idx)];
        if (item) {
          switchTab("scientific");
          document.getElementById("sci-input").value = item.expr;
          evaluateScientific();
        }
      });
    });
  }

  function switchTab(tabId) {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabId);
    });
    document.querySelectorAll(".tab-pane").forEach((pane) => {
      pane.classList.toggle("active", pane.id === `tab-${tabId}`);
    });
    document.getElementById("topbar-title").textContent = TAB_TITLES[tabId] || "OmniCalc";
    if (tabId === "graph" && !state.graphData) {
      plotGraph();
    }
  }

  // Navigation & Global Controls
  document.getElementById("nav-list").addEventListener("click", (e) => {
    const btn = e.target.closest(".nav-item");
    if (btn) switchTab(btn.dataset.tab);
  });

  document.getElementById("quick-photo-btn").addEventListener("click", () => switchTab("photo"));

  document.getElementById("history-toggle-btn").addEventListener("click", () => {
    document.getElementById("history-drawer").classList.toggle("hidden");
  });

  document.getElementById("clear-history-btn").addEventListener("click", () => {
    state.history = [];
    document.getElementById("history-count").textContent = "0";
    document.getElementById("history-list").innerHTML = `<div class="placeholder-msg">No calculations yet.</div>`;
  });

  document.getElementById("angle-segmented").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.angleMode = btn.dataset.angle;
    document.querySelectorAll("#angle-segmented .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    document.getElementById("sci-angle-badge").textContent = state.angleMode.toUpperCase();
  });

  document.getElementById("theme-toggle").addEventListener("click", (e) => {
    const html = document.documentElement;
    const isDark = html.getAttribute("data-theme") === "dark";
    html.setAttribute("data-theme", isDark ? "light" : "dark");
    e.currentTarget.textContent = isDark ? "🌙 Dark Mode" : "☀️ Light Mode";
    if (state.graphData) drawGraphCanvas();
  });

  // ---------------- TAB 1: SCIENTIFIC ----------------
  const sciInput = document.getElementById("sci-input");
  const sciPrimary = document.getElementById("sci-primary");
  const sciMeta = document.getElementById("sci-meta");
  const sciStepsBox = document.getElementById("sci-steps-box");

  function insertAtCursor(input, text) {
    const start = input.selectionStart ?? input.value.length;
    const end = input.selectionEnd ?? input.value.length;
    const val = text === "Ans" ? state.lastAns : text;
    input.value = input.value.slice(0, start) + val + input.value.slice(end);
    input.focus();
    const pos = start + val.length;
    input.setSelectionRange(pos, pos);
  }

  async function evaluateScientific() {
    const expr = sciInput.value.trim();
    if (!expr) return;
    try {
      const data = await postJSON("/api/calculate", {
        expression: expr,
        angle_mode: state.angleMode,
      });
      const displayVal = data.numeric || data.exact;
      sciPrimary.textContent = displayVal;
      sciPrimary.style.color = "var(--accent-2)";
      const metaParts = [];
      if (data.exact && data.exact !== displayVal) metaParts.push(`Exact: ${data.exact}`);
      if (data.fraction) metaParts.push(`Fraction: ${data.fraction}`);
      if (data.polar) metaParts.push(`Polar: ${data.polar}`);
      sciMeta.textContent = metaParts.join("  •  ");
      state.lastAns = String(data.numeric || data.exact);
      sciStepsBox.innerHTML = renderSolutionHtml(data);
      pushHistory(expr, displayVal);
    } catch (err) {
      sciPrimary.textContent = `Error: ${err.message}`;
      sciPrimary.style.color = "var(--danger)";
      sciMeta.textContent = "";
    }
  }

  sciInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      evaluateScientific();
    }
  });

  document.getElementById("sci-shift-btn").addEventListener("click", (e) => {
    state.shift = !state.shift;
    e.currentTarget.classList.toggle("active", state.shift);
    document.querySelectorAll("#sci-keypad .k-btn[data-shift]").forEach((btn) => {
      if (!btn.dataset.origLabel) btn.dataset.origLabel = btn.textContent;
      if (state.shift) {
        btn.textContent = btn.dataset.shift.replace("(", "");
      } else {
        btn.textContent = btn.dataset.origLabel;
      }
    });
  });

  document.getElementById("sci-keypad").addEventListener("click", (e) => {
    const btn = e.target.closest(".k-btn");
    if (!btn) return;
    const action = btn.dataset.action;
    if (action === "clear") {
      sciInput.value = "";
      sciPrimary.textContent = "0";
      sciMeta.textContent = "";
      sciStepsBox.classList.add("hidden");
      return;
    }
    if (action === "backspace") {
      const start = sciInput.selectionStart ?? sciInput.value.length;
      const end = sciInput.selectionEnd ?? sciInput.value.length;
      if (start !== end) {
        sciInput.value = sciInput.value.slice(0, start) + sciInput.value.slice(end);
        sciInput.setSelectionRange(start, start);
      } else if (start > 0) {
        sciInput.value = sciInput.value.slice(0, start - 1) + sciInput.value.slice(start);
        sciInput.setSelectionRange(start - 1, start - 1);
      }
      sciInput.focus();
      return;
    }
    if (action === "eval") {
      evaluateScientific();
      return;
    }
    const text = state.shift && btn.dataset.shift ? btn.dataset.shift : btn.dataset.insert;
    if (text) insertAtCursor(sciInput, text);
  });

  document.querySelectorAll(".tool-btn[data-insert]").forEach((btn) => {
    btn.addEventListener("click", () => insertAtCursor(sciInput, btn.dataset.insert));
  });

  document.querySelectorAll(".mem-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const op = btn.dataset.mem;
      const current = parseFloat(state.lastAns) || 0;
      if (op === "MC") state.memory = 0;
      if (op === "MR") insertAtCursor(sciInput, String(state.memory));
      if (op === "M+") state.memory += current;
      if (op === "M-") state.memory -= current;
      document.getElementById("sci-mem-badge").textContent = `M: ${Number(state.memory.toFixed(8))}`;
    });
  });

  document.getElementById("sci-copy-btn").addEventListener("click", () => {
    navigator.clipboard?.writeText(sciPrimary.textContent);
  });

  document.getElementById("sci-steps-btn").addEventListener("click", () => {
    sciStepsBox.classList.toggle("hidden");
  });

  document.getElementById("sci-graph-btn").addEventListener("click", () => {
    const expr = sciInput.value.trim() || "sin(x)";
    document.querySelector(".graph-fn-input").value = expr;
    switchTab("graph");
    plotGraph();
  });

  // ---------------- TAB 2: PHOTO & DRAW EQUATION SOLVER ----------------
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("equation-file-input");
  const ocrRecInput = document.getElementById("ocr-recognized-input");
  const ocrSolCard = document.getElementById("ocr-solution-card");
  const ocrBadge = document.getElementById("ocr-engine-badge");

  // Restore session vision settings
  const visProv = document.getElementById("vision-provider");
  const visKey = document.getElementById("vision-api-key");
  visProv.value = sessionStorage.getItem("omnicalc_vis_prov") || "";
  visKey.value = sessionStorage.getItem("omnicalc_vis_key") || "";
  visProv.addEventListener("change", () => sessionStorage.setItem("omnicalc_vis_prov", visProv.value));
  visKey.addEventListener("input", () => sessionStorage.setItem("omnicalc_vis_key", visKey.value));

  document.getElementById("photo-source-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    document.querySelectorAll("#photo-source-tabs .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    const isDraw = btn.dataset.psrc === "draw";
    document.getElementById("photo-upload-pane").classList.toggle("hidden", isDraw);
    document.getElementById("photo-draw-pane").classList.toggle("hidden", !isDraw);
  });

  function showOcrResult(data, originalSrc) {
    document.getElementById("photo-previews").classList.remove("hidden");
    if (originalSrc) document.getElementById("uploaded-preview").src = originalSrc;
    if (data.preprocessed_preview) document.getElementById("preprocessed-preview").src = data.preprocessed_preview;

    ocrBadge.textContent = `${data.engine} • ${Math.round((data.confidence || 0) * 100)}%`;
    ocrRecInput.value = data.recognized_text || "";

    if (data.solution) {
      ocrSolCard.innerHTML = renderSolutionHtml(data.solution);
      pushHistory(`📷 ${data.recognized_text}`, data.solution.numeric || data.solution.exact);
    } else if (data.solve_error) {
      ocrSolCard.innerHTML = `<div class="error-box">Recognized "${escapeHtml(data.recognized_text)}", but could not auto-solve: ${escapeHtml(data.solve_error)}. Edit the equation above and click Solve.</div>`;
    } else {
      ocrSolCard.innerHTML = `<div class="error-box">No equation detected in the image. Try a clearer crop or draw it larger.</div>`;
    }
  }

  async function processImageFile(file) {
    const origUrl = URL.createObjectURL(file);
    ocrBadge.textContent = "Scanning...";
    ocrSolCard.innerHTML = `<div class="placeholder-msg">Recognizing symbols and solving equation...</div>`;
    const form = new FormData();
    form.append("file", file);
    form.append("angle_mode", state.angleMode);
    if (visProv.value) form.append("vision_provider", visProv.value);
    if (visKey.value) form.append("vision_api_key", visKey.value);

    try {
      const res = await fetch("/api/ocr-solve", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "OCR failed");
      showOcrResult(data, origUrl);
    } catch (err) {
      ocrBadge.textContent = "Error";
      ocrSolCard.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
    }
  }

  async function processImageBase64(dataUrl) {
    ocrBadge.textContent = "Scanning...";
    ocrSolCard.innerHTML = `<div class="placeholder-msg">Recognizing symbols and solving equation...</div>`;
    try {
      const data = await postJSON("/api/ocr-solve-base64", {
        image_base64: dataUrl,
        angle_mode: state.angleMode,
        vision_provider: visProv.value || null,
        vision_api_key: visKey.value || null,
      });
      showOcrResult(data, dataUrl);
    } catch (err) {
      ocrBadge.textContent = "Error";
      ocrSolCard.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
    }
  }

  document.getElementById("browse-file-btn").addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files?.[0]) processImageFile(fileInput.files[0]);
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) processImageFile(file);
  });

  window.addEventListener("paste", (e) => {
    const photoActive = document.getElementById("tab-photo").classList.contains("active");
    if (!photoActive) return;
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) processImageFile(blob);
        break;
      }
    }
  });

  // Sample Equation Picture Generator
  document.querySelectorAll(".sample-img-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const eq = btn.dataset.eq;
      const c = document.createElement("canvas");
      c.width = 640;
      c.height = 170;
      const ctx = c.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, c.width, c.height);
      ctx.fillStyle = "#111827";

      if (eq === "(3x + 1)/2 = 7") {
        // Render real stacked fraction!
        ctx.font = "44px Arial";
        ctx.textAlign = "center";
        ctx.fillText("3x + 1", 210, 62);
        ctx.fillRect(110, 78, 200, 4);
        ctx.fillText("2", 210, 128);
        ctx.textAlign = "left";
        ctx.fillText("= 7", 335, 96);
      } else if (eq === "x^2 - 5x + 6 = 0") {
        ctx.font = "48px Arial";
        ctx.fillText("x", 90, 105);
        ctx.font = "28px Arial";
        ctx.fillText("2", 118, 76);
        ctx.font = "48px Arial";
        ctx.fillText("- 5x + 6 = 0", 145, 105);
      } else {
        ctx.font = "48px Arial";
        ctx.fillText(eq, 90, 102);
      }
      processImageBase64(c.toDataURL("image/png"));
    });
  });

  // Draw Canvas
  const drawCanvas = document.getElementById("draw-canvas");
  const drawCtx = drawCanvas.getContext("2d");

  function redrawPad() {
    drawCtx.fillStyle = "#ffffff";
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
    drawCtx.lineCap = "round";
    drawCtx.lineJoin = "round";
    drawCtx.strokeStyle = "#0f172a";
    for (const stroke of state.drawStrokes) {
      if (stroke.pts.length < 2) continue;
      drawCtx.lineWidth = stroke.size;
      drawCtx.beginPath();
      drawCtx.moveTo(stroke.pts[0].x, stroke.pts[0].y);
      for (let i = 1; i < stroke.pts.length; i++) {
        drawCtx.lineTo(stroke.pts[i].x, stroke.pts[i].y);
      }
      drawCtx.stroke();
    }
  }
  redrawPad();

  function getCanvasPos(ev) {
    const rect = drawCanvas.getBoundingClientRect();
    return {
      x: ((ev.clientX - rect.left) * drawCanvas.width) / rect.width,
      y: ((ev.clientY - rect.top) * drawCanvas.height) / rect.height,
    };
  }

  drawCanvas.addEventListener("pointerdown", (e) => {
    drawCanvas.setPointerCapture(e.pointerId);
    state.currentStroke = { size: Number(document.getElementById("pen-size").value), pts: [getCanvasPos(e)] };
    state.drawStrokes.push(state.currentStroke);
  });
  drawCanvas.addEventListener("pointermove", (e) => {
    if (!state.currentStroke) return;
    state.currentStroke.pts.push(getCanvasPos(e));
    redrawPad();
  });
  drawCanvas.addEventListener("pointerup", () => {
    state.currentStroke = null;
  });

  document.getElementById("draw-undo-btn").addEventListener("click", () => {
    state.drawStrokes.pop();
    redrawPad();
  });
  document.getElementById("draw-clear-btn").addEventListener("click", () => {
    state.drawStrokes = [];
    redrawPad();
  });
  document.getElementById("draw-solve-btn").addEventListener("click", () => {
    processImageBase64(drawCanvas.toDataURL("image/png"));
  });

  document.getElementById("ocr-resolve-btn").addEventListener("click", async () => {
    const eq = ocrRecInput.value.trim();
    if (!eq) return;
    try {
      const data = await postJSON("/api/calculate", { expression: eq, angle_mode: state.angleMode });
      ocrSolCard.innerHTML = renderSolutionHtml(data);
      pushHistory(eq, data.numeric || data.exact);
    } catch (err) {
      ocrSolCard.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
    }
  });

  document.getElementById("ocr-to-graph-btn").addEventListener("click", () => {
    const eq = ocrRecInput.value.trim();
    if (!eq) return;
    document.querySelector(".graph-fn-input").value = eq;
    switchTab("graph");
    plotGraph();
  });
  document.getElementById("ocr-to-algebra-btn").addEventListener("click", () => {
    const eq = ocrRecInput.value.trim();
    if (!eq) return;
    document.getElementById("alg-input").value = eq;
    switchTab("algebra");
  });

  // ---------------- TAB 3: ALGEBRA ----------------
  async function runAlgebra(action) {
    const eq = document.getElementById("alg-input").value.trim();
    const variable = document.getElementById("alg-var").value.trim() || null;
    const out = document.getElementById("alg-output");
    if (!eq) return;
    try {
      const data = await postJSON("/api/solve", {
        equation: eq,
        variable,
        action,
        angle_mode: state.angleMode,
      });
      out.innerHTML = renderSolutionHtml(data);
      pushHistory(`${action}: ${eq}`, data.exact);
    } catch (err) {
      out.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
    }
  }

  document.querySelectorAll(".alg-action-btn").forEach((btn) => {
    btn.addEventListener("click", () => runAlgebra(btn.dataset.action));
  });
  document.querySelectorAll(".alg-ex").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("alg-input").value = btn.dataset.eq;
      runAlgebra("solve");
    });
  });

  // ---------------- TAB 4: CALCULUS ----------------
  function updateCalculusFields(op) {
    state.calcOp = op;
    document.querySelectorAll("#calc-op-tabs .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.calcop === op));
    document.getElementById("calc-order-wrap").classList.toggle("hidden", !["derivative", "series"].includes(op));
    document.getElementById("calc-point-wrap").classList.toggle("hidden", !["derivative", "limit", "series"].includes(op));
    document.getElementById("calc-lower-wrap").classList.toggle("hidden", !["integral", "sum", "product"].includes(op));
    document.getElementById("calc-upper-wrap").classList.toggle("hidden", !["integral", "sum", "product"].includes(op));
    document.getElementById("calc-dir-wrap").classList.toggle("hidden", op !== "limit");
  }

  document.getElementById("calc-op-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (btn) updateCalculusFields(btn.dataset.calcop);
  });

  async function runCalculus() {
    const out = document.getElementById("calc-output");
    try {
      const data = await postJSON("/api/calculus", {
        operation: state.calcOp,
        expression: document.getElementById("calc-expr").value,
        variable: document.getElementById("calc-var").value || "x",
        order: Number(document.getElementById("calc-order").value || 1),
        lower: document.getElementById("calc-lower").value,
        upper: document.getElementById("calc-upper").value,
        point: document.getElementById("calc-point").value,
        direction: document.getElementById("calc-dir").value,
        angle_mode: state.angleMode,
      });
      out.innerHTML = renderSolutionHtml(data);
      pushHistory(`${state.calcOp}(${document.getElementById("calc-expr").value})`, data.exact);
    } catch (err) {
      out.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
    }
  }

  document.getElementById("calc-run-btn").addEventListener("click", runCalculus);
  document.querySelectorAll(".calc-ex").forEach((btn) => {
    btn.addEventListener("click", () => {
      updateCalculusFields(btn.dataset.op);
      document.getElementById("calc-expr").value = btn.dataset.expr;
      document.getElementById("calc-point").value = btn.dataset.pt || "";
      document.getElementById("calc-lower").value = btn.dataset.lo || "";
      document.getElementById("calc-upper").value = btn.dataset.hi || "";
      runCalculus();
    });
  });

  // ---------------- TAB 5: 2D GRAPHING ----------------
  const graphCanvas = document.getElementById("graph-canvas");
  const gCtx = graphCanvas.getContext("2d");

  async function plotGraph() {
    const exprs = Array.from(document.querySelectorAll(".graph-fn-input"))
      .map((i) => i.value.trim())
      .filter(Boolean);
    const xmin = Number(document.getElementById("graph-xmin").value);
    const xmax = Number(document.getElementById("graph-xmax").value);
    const rootsBox = document.getElementById("graph-roots-info");
    if (!exprs.length) return;

    try {
      const data = await postJSON("/api/graph", {
        expressions: exprs,
        x_min: xmin,
        x_max: xmax,
        samples: 500,
        angle_mode: state.angleMode,
      });
      state.graphData = data;
      drawGraphCanvas();
      rootsBox.innerHTML = data.series
        .map(
          (s, idx) =>
            `<div><span class="color-dot" style="display:inline-block;background:${GRAPH_COLORS[idx % GRAPH_COLORS.length]}"></span> <strong>${escapeHtml(s.expression)}</strong> — Roots: ${s.roots.length ? s.roots.join(", ") : "none in view"}</div>`
        )
        .join("");
    } catch (err) {
      rootsBox.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
    }
  }

  function getGraphBounds() {
    const d = state.graphData;
    const xmin = d.x_min;
    const xmax = d.x_max;
    const aspect = graphCanvas.height / graphCanvas.width;
    const yHalf = ((xmax - xmin) * aspect) / 2 / state.graphYScale;
    const ymin = -yHalf + state.graphPanY;
    const ymax = yHalf + state.graphPanY;
    return { xmin, xmax, ymin, ymax };
  }

  function drawGraphCanvas(hoverPos = null) {
    if (!state.graphData) return;
    const W = graphCanvas.width;
    const H = graphCanvas.height;
    const { xmin, xmax, ymin, ymax } = getGraphBounds();
    const toPx = (x) => ((x - xmin) / (xmax - xmin)) * W;
    const toPy = (y) => H - ((y - ymin) / (ymax - ymin)) * H;

    gCtx.fillStyle = "#0a0f1a";
    gCtx.fillRect(0, 0, W, H);

    // Nice grid spacing
    const span = xmax - xmin;
    const rawStep = span / 10;
    const pow10 = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const step = [1, 2, 5, 10].map((m) => m * pow10).find((s) => span / s <= 14) || pow10;

    gCtx.lineWidth = 1;
    gCtx.strokeStyle = "#1c283d";
    gCtx.font = "11px monospace";
    gCtx.fillStyle = "#64748b";

    for (let gx = Math.ceil(xmin / step) * step; gx <= xmax; gx += step) {
      const px = toPx(gx);
      gCtx.beginPath();
      gCtx.moveTo(px, 0);
      gCtx.lineTo(px, H);
      gCtx.stroke();
      if (Math.abs(gx) > 1e-9) gCtx.fillText(Number(gx.toFixed(3)), px + 3, Math.min(H - 6, Math.max(14, toPy(0) + 14)));
    }
    for (let gy = Math.ceil(ymin / step) * step; gy <= ymax; gy += step) {
      const py = toPy(gy);
      gCtx.beginPath();
      gCtx.moveTo(0, py);
      gCtx.lineTo(W, py);
      gCtx.stroke();
      if (Math.abs(gy) > 1e-9) gCtx.fillText(Number(gy.toFixed(3)), Math.min(W - 36, Math.max(6, toPx(0) + 6)), py - 4);
    }

    // Axes
    gCtx.strokeStyle = "#475569";
    gCtx.lineWidth = 1.6;
    if (xmin <= 0 && xmax >= 0) {
      const ax = toPx(0);
      gCtx.beginPath();
      gCtx.moveTo(ax, 0);
      gCtx.lineTo(ax, H);
      gCtx.stroke();
    }
    if (ymin <= 0 && ymax >= 0) {
      const ay = toPy(0);
      gCtx.beginPath();
      gCtx.moveTo(0, ay);
      gCtx.lineTo(W, ay);
      gCtx.stroke();
    }

    // Plot series
    state.graphData.series.forEach((s, idx) => {
      gCtx.strokeStyle = GRAPH_COLORS[idx % GRAPH_COLORS.length];
      gCtx.lineWidth = 2.4;
      gCtx.beginPath();
      let started = false;
      let prevPy = null;
      for (let i = 0; i < s.x.length; i++) {
        const y = s.y[i];
        if (y === null || !Number.isFinite(y)) {
          started = false;
          prevPy = null;
          continue;
        }
        const px = toPx(s.x[i]);
        const py = toPy(y);
        if (prevPy !== null && Math.abs(py - prevPy) > H * 0.75) {
          started = false;
        }
        if (!started) {
          gCtx.moveTo(px, py);
          started = true;
        } else {
          gCtx.lineTo(px, py);
        }
        prevPy = py;
      }
      gCtx.stroke();
    });

    if (hoverPos) {
      gCtx.strokeStyle = "rgba(148,163,184,0.4)";
      gCtx.lineWidth = 1;
      gCtx.setLineDash([4, 4]);
      gCtx.beginPath();
      gCtx.moveTo(hoverPos.px, 0);
      gCtx.lineTo(hoverPos.px, H);
      gCtx.moveTo(0, hoverPos.py);
      gCtx.lineTo(W, hoverPos.py);
      gCtx.stroke();
      gCtx.setLineDash([]);
    }
  }

  document.getElementById("graph-plot-btn").addEventListener("click", plotGraph);
  document.getElementById("graph-zoom-in").addEventListener("click", () => {
    const xmin = Number(document.getElementById("graph-xmin").value);
    const xmax = Number(document.getElementById("graph-xmax").value);
    const mid = (xmin + xmax) / 2;
    const half = (xmax - xmin) * 0.35;
    document.getElementById("graph-xmin").value = (mid - half).toFixed(2);
    document.getElementById("graph-xmax").value = (mid + half).toFixed(2);
    plotGraph();
  });
  document.getElementById("graph-zoom-out").addEventListener("click", () => {
    const xmin = Number(document.getElementById("graph-xmin").value);
    const xmax = Number(document.getElementById("graph-xmax").value);
    const mid = (xmin + xmax) / 2;
    const half = (xmax - xmin) * 0.75;
    document.getElementById("graph-xmin").value = (mid - half).toFixed(2);
    document.getElementById("graph-xmax").value = (mid + half).toFixed(2);
    plotGraph();
  });
  document.getElementById("graph-reset-btn").addEventListener("click", () => {
    document.getElementById("graph-xmin").value = -10;
    document.getElementById("graph-xmax").value = 10;
    state.graphPanY = 0;
    state.graphYScale = 1;
    plotGraph();
  });

  let graphDrag = null;
  graphCanvas.addEventListener("mousedown", (e) => {
    graphDrag = { x: e.clientX, y: e.clientY, xmin: Number(document.getElementById("graph-xmin").value), xmax: Number(document.getElementById("graph-xmax").value), panY: state.graphPanY };
  });
  window.addEventListener("mouseup", () => {
    if (graphDrag) {
      graphDrag = null;
      plotGraph();
    }
  });
  graphCanvas.addEventListener("mousemove", (e) => {
    if (!state.graphData) return;
    const rect = graphCanvas.getBoundingClientRect();
    const px = ((e.clientX - rect.left) * graphCanvas.width) / rect.width;
    const py = ((e.clientY - rect.top) * graphCanvas.height) / rect.height;
    if (graphDrag) {
      const dx = ((e.clientX - graphDrag.x) / rect.width) * (graphDrag.xmax - graphDrag.xmin);
      const { ymin, ymax } = getGraphBounds();
      const dy = ((e.clientY - graphDrag.y) / rect.height) * (ymax - ymin);
      document.getElementById("graph-xmin").value = (graphDrag.xmin - dx).toFixed(3);
      document.getElementById("graph-xmax").value = (graphDrag.xmax - dx).toFixed(3);
      state.graphPanY = graphDrag.panY + dy;
      drawGraphCanvas();
      return;
    }
    const { xmin, xmax, ymin, ymax } = getGraphBounds();
    const xVal = xmin + (px / graphCanvas.width) * (xmax - xmin);
    const yVal = ymax - (py / graphCanvas.height) * (ymax - ymin);
    document.getElementById("graph-coords").textContent = `x = ${xVal.toFixed(3)},   y = ${yVal.toFixed(3)}`;
    drawGraphCanvas({ px, py });
  });
  graphCanvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 0.85 : 1.18;
    const xmin = Number(document.getElementById("graph-xmin").value);
    const xmax = Number(document.getElementById("graph-xmax").value);
    const mid = (xmin + xmax) / 2;
    const half = ((xmax - xmin) / 2) * factor;
    document.getElementById("graph-xmin").value = (mid - half).toFixed(3);
    document.getElementById("graph-xmax").value = (mid + half).toFixed(3);
    plotGraph();
  });

  // ---------------- TAB 6: MATRICES ----------------
  function buildMatrixGrid(containerId, rows, cols, defaults) {
    const el = document.getElementById(containerId);
    el.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
    el.innerHTML = "";
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const inp = document.createElement("input");
        inp.type = "text";
        inp.value = defaults?.[r]?.[c] ?? (r === c ? "1" : "0");
        el.appendChild(inp);
      }
    }
  }

  function readMatrixGrid(containerId, rows, cols) {
    const inputs = Array.from(document.getElementById(containerId).querySelectorAll("input"));
    const mat = [];
    for (let r = 0; r < rows; r++) {
      mat.push(inputs.slice(r * cols, (r + 1) * cols).map((i) => i.value.trim() || "0"));
    }
    return mat;
  }

  function renderMatrixTable(mat) {
    return `<table class="mat-result-table">${mat
      .map((row) => `<tr>${row.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`)
      .join("")}</table>`;
  }

  function refreshMatrices() {
    buildMatrixGrid("matrix-a-grid", Number(document.getElementById("mat-a-rows").value), Number(document.getElementById("mat-a-cols").value), [
      ["2", "1", "0"],
      ["1", "3", "1"],
      ["0", "1", "2"],
    ]);
    buildMatrixGrid("matrix-b-grid", Number(document.getElementById("mat-b-rows").value), Number(document.getElementById("mat-b-cols").value), [
      ["1", "0", "2"],
      ["0", "1", "1"],
      ["2", "1", "0"],
    ]);
  }
  ["mat-a-rows", "mat-a-cols", "mat-b-rows", "mat-b-cols"].forEach((id) => {
    document.getElementById(id).addEventListener("change", refreshMatrices);
  });
  refreshMatrices();

  document.querySelectorAll(".mat-op-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const op = btn.dataset.mop;
      const ar = Number(document.getElementById("mat-a-rows").value);
      const ac = Number(document.getElementById("mat-a-cols").value);
      const br = Number(document.getElementById("mat-b-rows").value);
      const bc = Number(document.getElementById("mat-b-cols").value);
      const matA = readMatrixGrid("matrix-a-grid", ar, ac);
      const matB = readMatrixGrid("matrix-b-grid", br, bc);
      const out = document.getElementById("mat-output");

      try {
        const payload = { operation: op, matrix_a: matA };
        if (["add", "sub", "mul"].includes(op)) payload.matrix_b = matB;
        if (op === "solve") payload.vector_b = matB.map((row) => row[0]);

        const data = await postJSON("/api/matrix", payload);
        if (data.matrix) {
          out.innerHTML = `<div class="sol-answer">${op.toUpperCase()} Result</div>${renderMatrixTable(data.matrix)}`;
        } else if (data.L && data.U) {
          out.innerHTML = `<div class="sol-answer">LU Decomposition</div><div class="split-two"><div><strong>L</strong>${renderMatrixTable(data.L.matrix)}</div><div><strong>U</strong>${renderMatrixTable(data.U.matrix)}</div></div>`;
        } else if (data.eigenpairs) {
          out.innerHTML =
            `<div class="sol-answer">Eigenvalues & Eigenvectors</div>` +
            data.eigenpairs
              .map(
                (ep) =>
                  `<div class="step-item"><div class="step-title">λ = ${escapeHtml(ep.eigenvalue)} (mult ${ep.multiplicity})</div><div class="step-body">v = ${escapeHtml(JSON.stringify(ep.eigenvectors))}</div></div>`
              )
              .join("");
        } else {
          out.innerHTML = `<div class="sol-answer">${op.toUpperCase()} = ${escapeHtml(data.scalar ?? data.exact)}</div>` + (data.numeric ? `<div class="sol-sub">≈ ${escapeHtml(data.numeric)}</div>` : "");
        }
      } catch (err) {
        out.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
      }
    });
  });

  // ---------------- TAB 7: STATISTICS ----------------
  document.getElementById("stats-mode-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.statsMode = btn.dataset.smode;
    document.querySelectorAll("#stats-mode-tabs .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    ["descriptive", "regression", "distribution"].forEach((m) => {
      document.getElementById(`stats-${m}-pane`).classList.toggle("hidden", m !== state.statsMode);
    });
  });

  function parseNumberList(str) {
    return str
      .split(/[\s,;]+/)
      .map((s) => s.trim())
      .filter(Boolean)
      .map(Number)
      .filter((n) => !Number.isNaN(n));
  }

  document.getElementById("stats-desc-btn").addEventListener("click", async () => {
    const nums = parseNumberList(document.getElementById("stats-data-input").value);
    const out = document.getElementById("stats-desc-output");
    const canvas = document.getElementById("stats-hist-canvas");
    try {
      const d = await postJSON("/api/stats", { mode: "descriptive", data: nums });
      const tiles = [
        ["Count", d.count],
        ["Sum", d.sum.toFixed(4)],
        ["Mean", d.mean.toFixed(6)],
        ["Median", d.median.toFixed(6)],
        ["Mode", `${d.mode_value} (×${d.mode_count})`],
        ["Std Dev (Samp)", d.std_sample.toFixed(6)],
        ["Std Dev (Pop)", d.std_population.toFixed(6)],
        ["Variance (Samp)", d.variance_sample.toFixed(6)],
        ["Min / Max", `${d.min} / ${d.max}`],
        ["Q1 / Q3 / IQR", `${d.q1.toFixed(2)} / ${d.q3.toFixed(2)} / ${d.iqr.toFixed(2)}`],
        ["Skewness", d.skewness.toFixed(4)],
        ["Kurtosis", d.kurtosis.toFixed(4)],
      ];
      out.innerHTML = tiles.map(([k, v]) => `<div class="stat-tile"><div class="stat-k">${k}</div><div class="stat-v">${escapeHtml(v)}</div></div>`).join("");

      // Draw Histogram
      canvas.classList.remove("hidden");
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#0a0f1a";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      const counts = d.histogram.counts;
      const maxC = Math.max(...counts, 1);
      const bw = (canvas.width - 40) / counts.length;
      counts.forEach((c, idx) => {
        const bh = ((canvas.height - 40) * c) / maxC;
        ctx.fillStyle = "#38bdf8";
        ctx.fillRect(20 + idx * bw + 3, canvas.height - 22 - bh, Math.max(4, bw - 6), bh);
        ctx.fillStyle = "#94a3b8";
        ctx.font = "11px monospace";
        ctx.fillText(String(c), 20 + idx * bw + bw / 2 - 4, canvas.height - 26 - bh);
      });
    } catch (err) {
      out.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
    }
  });

  document.getElementById("stats-reg-btn").addEventListener("click", async () => {
    const xData = parseNumberList(document.getElementById("reg-x-input").value);
    const yData = parseNumberList(document.getElementById("reg-y-input").value);
    const out = document.getElementById("stats-reg-output");
    const canvas = document.getElementById("stats-reg-canvas");
    try {
      const d = await postJSON("/api/stats", { mode: "regression", x_data: xData, y_data: yData });
      out.innerHTML = `<div class="sol-answer">${escapeHtml(d.equation)}</div><div class="sol-sub">R² = ${d.r_squared.toFixed(6)} • r = ${d.r_value.toFixed(6)} • p-value = ${d.p_value.toExponential(3)}</div>`;
      canvas.classList.remove("hidden");
      const ctx = canvas.getContext("2d");
      const W = canvas.width, H = canvas.height;
      ctx.fillStyle = "#0a0f1a";
      ctx.fillRect(0, 0, W, H);
      const xmin = Math.min(...xData), xmax = Math.max(...xData);
      const ymin = Math.min(...yData), ymax = Math.max(...yData);
      const pad = 28;
      const tx = (v) => pad + ((v - xmin) / Math.max(xmax - xmin, 1e-6)) * (W - 2 * pad);
      const ty = (v) => H - pad - ((v - ymin) / Math.max(ymax - ymin, 1e-6)) * (H - 2 * pad);

      // Line
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(tx(xmin), ty(d.slope * xmin + d.intercept));
      ctx.lineTo(tx(xmax), ty(d.slope * xmax + d.intercept));
      ctx.stroke();

      // Points
      ctx.fillStyle = "#38bdf8";
      d.points.forEach((p) => {
        ctx.beginPath();
        ctx.arc(tx(p.x), ty(p.y), 5, 0, Math.PI * 2);
        ctx.fill();
      });
    } catch (err) {
      out.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
    }
  });

  document.getElementById("dist-type").addEventListener("change", (e) => {
    const t = e.target.value;
    const p1 = document.getElementById("dist-p1");
    const p2 = document.getElementById("dist-p2");
    const p1Lbl = document.getElementById("dist-p1-lbl");
    const p2Lbl = document.getElementById("dist-p2-lbl");
    if (t === "normal") {
      p1Lbl.childNodes[0].textContent = "Mean μ ";
      p2Lbl.classList.remove("hidden");
      p2Lbl.childNodes[0].textContent = "Std Dev σ ";
      p1.value = 0; p2.value = 1;
    } else if (t === "binomial") {
      p1Lbl.childNodes[0].textContent = "Trials n ";
      p2Lbl.classList.remove("hidden");
      p2Lbl.childNodes[0].textContent = "Prob p ";
      p1.value = 10; p2.value = 0.5;
    } else {
      p1Lbl.childNodes[0].textContent = "Rate λ ";
      p2Lbl.classList.add("hidden");
      p1.value = 3;
    }
  });

  document.getElementById("stats-dist-btn").addEventListener("click", async () => {
    const dist = document.getElementById("dist-type").value;
    const p1 = Number(document.getElementById("dist-p1").value);
    const p2 = Number(document.getElementById("dist-p2").value);
    const x = Number(document.getElementById("dist-x").value);
    const params = dist === "normal" ? { mu: p1, sigma: p2, x } : dist === "binomial" ? { n: p1, p: p2, k: x } : { lambda: p1, k: x };
    const out = document.getElementById("stats-dist-output");
    try {
      const d = await postJSON("/api/stats", { mode: "distribution", dist, params });
      const lines = Object.entries(d)
        .filter(([k]) => !["mode", "distribution"].includes(k))
        .map(([k, v]) => `<div class="step-item"><div class="step-title">${k.toUpperCase()}</div><div class="step-body">${Number(v).toPrecision(8)}</div></div>`)
        .join("");
      out.innerHTML = `<div class="sol-answer">${d.distribution} Distribution</div>${lines}`;
    } catch (err) {
      out.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
    }
  });

  // ---------------- TAB 8: PROGRAMMER & NUMBER THEORY ----------------
  document.querySelectorAll(".prog-op").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const out = document.getElementById("prog-output");
      try {
        const d = await postJSON("/api/programmer", {
          operation: btn.dataset.pop,
          value: document.getElementById("prog-val").value,
          base: Number(document.getElementById("prog-base").value),
          b_value: document.getElementById("prog-b").value,
          bit_width: Number(document.getElementById("prog-bits").value),
        });
        out.innerHTML = `
          <div class="step-item"><div class="step-title">DEC (Signed / Unsigned)</div><div class="step-body">${d.signed} / ${d.unsigned}</div></div>
          <div class="step-item"><div class="step-title">HEX</div><div class="step-body">${d.hex}</div></div>
          <div class="step-item"><div class="step-title">OCT</div><div class="step-body">${d.octal}</div></div>
          <div class="step-item"><div class="step-title">BIN</div><div class="step-body">${d.binary}</div></div>`;
      } catch (err) {
        out.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
      }
    });
  });

  document.getElementById("nt-run-btn").addEventListener("click", async () => {
    const out = document.getElementById("nt-output");
    try {
      const d = await postJSON("/api/programmer", {
        operation: "number_theory",
        value: document.getElementById("nt-n").value,
        b_value: document.getElementById("nt-m").value,
        modulus: document.getElementById("nt-mod").value,
      });
      let html = `
        <div class="sol-answer">${d.n} is ${d.is_prime ? "PRIME" : "COMPOSITE"}</div>
        <div class="step-item"><div class="step-title">Prime Factorization</div><div class="step-body">${escapeHtml(d.factorization)}</div></div>
        <div class="step-item"><div class="step-title">Euler Totient φ(n)</div><div class="step-body">${d.totient}</div></div>
        <div class="step-item"><div class="step-title">Divisors (${d.divisors.length})</div><div class="step-body">${d.divisors.join(", ")}</div></div>`;
      if (d.gcd !== undefined) {
        html += `<div class="step-item"><div class="step-title">GCD / LCM</div><div class="step-body">gcd = ${d.gcd}, lcm = ${d.lcm}</div></div>`;
      }
      if (d.pow_mod !== undefined) {
        html += `<div class="step-item"><div class="step-title">Modular Arithmetic</div><div class="step-body">n^m mod M = ${d.pow_mod} • n⁻¹ mod M = ${d.mod_inverse ?? "none (not coprime)"}</div></div>`;
      }
      out.innerHTML = html;
    } catch (err) {
      out.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
    }
  });

  // ---------------- TAB 9: UNITS & FINANCE ----------------
  let UNIT_CATALOG = {};
  async function loadUnits() {
    const res = await fetch("/api/units");
    UNIT_CATALOG = await res.json();
    const catSel = document.getElementById("unit-category");
    catSel.innerHTML = Object.keys(UNIT_CATALOG)
      .map((c) => `<option value="${c}">${c.charAt(0).toUpperCase() + c.slice(1)}</option>`)
      .join("");
    populateUnitDropdowns();
  }

  function populateUnitDropdowns() {
    const cat = document.getElementById("unit-category").value;
    const units = UNIT_CATALOG[cat] || [];
    const fromSel = document.getElementById("unit-from");
    const toSel = document.getElementById("unit-to");
    fromSel.innerHTML = units.map((u) => `<option value="${u}">${u}</option>`).join("");
    toSel.innerHTML = units.map((u) => `<option value="${u}">${u}</option>`).join("");
    if (units.length > 1) toSel.selectedIndex = 1;
  }

  document.getElementById("unit-category").addEventListener("change", populateUnitDropdowns);
  document.getElementById("unit-swap-btn").addEventListener("click", () => {
    const f = document.getElementById("unit-from");
    const t = document.getElementById("unit-to");
    const tmp = f.value;
    f.value = t.value;
    t.value = tmp;
    document.getElementById("unit-convert-btn").click();
  });
  document.getElementById("unit-convert-btn").addEventListener("click", async () => {
    const out = document.getElementById("unit-output");
    try {
      const d = await postJSON("/api/convert", {
        category: document.getElementById("unit-category").value,
        value: Number(document.getElementById("unit-value").value),
        from_unit: document.getElementById("unit-from").value,
        to_unit: document.getElementById("unit-to").value,
      });
      out.innerHTML = `<div class="sol-answer">${d.value} ${escapeHtml(d.from)} = ${Number(d.result.toPrecision(10))} ${escapeHtml(d.to)}</div>`;
    } catch (err) {
      out.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
    }
  });
  loadUnits();

  document.getElementById("fin-mode-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.finMode = btn.dataset.fmode;
    document.querySelectorAll("#fin-mode-tabs .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    document.getElementById("fin-n-lbl").classList.toggle("hidden", state.finMode !== "compound");
    document.getElementById("fin-p1-lbl").childNodes[0].textContent = state.finMode === "cagr" ? "Start Value ($) " : "Principal ($) ";
    document.getElementById("fin-p2-lbl").childNodes[0].textContent = state.finMode === "cagr" ? "End Value ($) " : "Annual Rate (%) ";
  });

  document.getElementById("fin-calc-btn").addEventListener("click", async () => {
    const p1 = Number(document.getElementById("fin-p1").value);
    const p2 = Number(document.getElementById("fin-p2").value);
    const years = Number(document.getElementById("fin-years").value);
    const n = Number(document.getElementById("fin-n").value);
    const params =
      state.finMode === "compound"
        ? { principal: p1, rate: p2, years, compounds_per_year: n }
        : state.finMode === "loan"
        ? { principal: p1, rate: p2, years }
        : { start_value: p1, end_value: p2, years };

    const out = document.getElementById("fin-output");
    try {
      const d = await postJSON("/api/finance", { mode: state.finMode, params });
      out.innerHTML = Object.entries(d)
        .map(([k, v]) => `<div class="step-item"><div class="step-title">${k.replace(/_/g, " ").toUpperCase()}</div><div class="step-body">${Number(v).toLocaleString(undefined, { maximumFractionDigits: 4 })}</div></div>`)
        .join("");
    } catch (err) {
      out.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
    }
  });
})();
