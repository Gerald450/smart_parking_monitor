const setupView = document.getElementById("setup-view");
const liveView = document.getElementById("live-view");
const canvas = document.getElementById("setup-canvas");
const context = canvas.getContext("2d");
const setupTitle = document.getElementById("setup-title");
const setupHelp = document.getElementById("setup-help");
const setupSteps = [...document.querySelectorAll("#setup-steps li")];
const drawHint = document.getElementById("draw-hint");
const nextBtn = document.getElementById("next-btn");
const backBtn = document.getElementById("back-btn");
const undoBtn = document.getElementById("undo-btn");
const autoBtn = document.getElementById("auto-btn");
const autoLiveBtn = document.getElementById("auto-live-btn");
const aiBtn = document.getElementById("ai-btn");
const aiLiveBtn = document.getElementById("ai-live-btn");
const groqKeyInput = document.getElementById("groq-key");
const deleteBtn = document.getElementById("delete-btn");
const duplicateBtn = document.getElementById("duplicate-btn");
const editLiveBtn = document.getElementById("edit-live-btn");
const resetBtn = document.getElementById("reset-btn");
const stopBtn = document.getElementById("stop-btn");
const changeInputBtn = document.getElementById("change-input-btn");
const lotImage = document.getElementById("lot-image");
const lotOverlay = document.getElementById("lot-overlay");
const lotTitle = document.getElementById("lot-title");
const sourceLine = document.getElementById("source-line");
const sourcePill = document.getElementById("source-pill");
const availableCount = document.getElementById("available-count");
const occupiedCount = document.getElementById("occupied-count");
const unknownCount = document.getElementById("unknown-count");
const suggestion = document.getElementById("suggestion");
const updatedAt = document.getElementById("updated-at");
const livePill = document.getElementById("live-pill");
const clock = document.getElementById("clock");
const stallBoard = document.getElementById("stall-board");
const ringFill = document.getElementById("ring-fill");
const openPercent = document.getElementById("open-percent");
const capacityLine = document.getElementById("capacity-line");
const inputForm = document.getElementById("input-form");
const inputList = document.getElementById("input-list");
const inputPath = document.getElementById("input-path");
const replayToggle = document.getElementById("replay-toggle");
const stableFramesInput = document.getElementById("stable-frames");
const edgeThresholdInput = document.getElementById("edge-threshold");
const useInputBtn = document.getElementById("use-input-btn");
const inputKind = document.getElementById("input-kind");
const inputError = document.getElementById("input-error");
const rowCountFields = document.getElementById("row-count-fields");
const thresholdField = document.getElementById("threshold-field");
const spaceThreshold = document.getElementById("space-threshold");
const setupStage = document.getElementById("setup-stage");
const liveStage = document.getElementById("live-stage");

const RING_LENGTH = 2 * Math.PI * 40;
const POLL_MS = 2000;
const KNOWN_STATUSES = new Set(["AVAILABLE", "OCCUPIED", "UNKNOWN"]);
const LAYOUT_STORAGE_KEY = "parkline-lot-layout";

function selectedLotLayout() {
  const chosen = document.querySelector('input[name="lot-layout"]:checked');
  return chosen && chosen.value === "angled" ? "angled" : "straight";
}

function setLotLayout(layout) {
  const value = layout === "angled" ? "angled" : "straight";
  const radio = document.querySelector(`input[name="lot-layout"][value="${value}"]`);
  if (radio) radio.checked = true;
  try {
    window.localStorage.setItem(LAYOUT_STORAGE_KEY, value);
  } catch (error) {
    // Ignore storage failures in private browsing.
  }
  return value;
}

function storedLotLayout() {
  try {
    return window.localStorage.getItem(LAYOUT_STORAGE_KEY);
  } catch (error) {
    return null;
  }
}

const STEP_COPY = [
  {
    title: "Mark each parking row",
    help: "Click the four painted corners of a parking row, going around its outline. Then enter how many spaces are in that row.",
    hint: "Click corner 1 of 4",
    next: "Generate spaces",
  },
  {
    title: "Adjust the spaces",
    help: "Drag a corner to follow the painted stall. Duplicate a space onto another row. Arrow keys nudge; Delete removes the selection.",
    hint: "Click a space to edit it",
    next: "Start monitoring",
  },
];

let lotPhoto = null;
let step = 0;
let drawing = null;
let drawStart = null;
let rows = [];
let rowCounts = [];
let pendingPoints = [];
let previewSpaces = [];
let currentFilter = "all";
let selectedStall = null;
let lastStatus = null;
let pollTimer = null;
let selectedEditIndex = null;
let editAction = null;
let editStart = null;
let editOrigin = null;
let editingExisting = false;

const HANDLE_SIZE = 18;

function fitStage(stage, width, height) {
  if (!stage || !width || !height) return;
  stage.style.aspectRatio = `${width} / ${height}`;
}

function show(view) {
  const isSetup = view === "setup";
  setupView.hidden = !isSetup;
  liveView.hidden = isSetup;
  setupView.classList.toggle("hidden", !isSetup);
  liveView.classList.toggle("hidden", isSetup);
}

function pad(value) {
  return String(value).padStart(2, "0");
}

function tickClock() {
  const now = new Date();
  clock.textContent = `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(
    now.getSeconds()
  )}`;
}

async function fetchJSON(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const payload = await response.json();
      if (payload.error) message = payload.error;
    } catch (error) {
      // Keep the generic message when the body is not JSON.
    }
    throw new Error(message);
  }
  return response.json();
}

function loadLotPhoto() {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Could not load the lot photo."));
    image.src = `/lot_frame.jpg?t=${Date.now()}`;
  });
}

function canvasPoint(event) {
  const bounds = canvas.getBoundingClientRect();
  const scaleX = canvas.width / bounds.width;
  const scaleY = canvas.height / bounds.height;
  return {
    x: Math.round((event.clientX - bounds.left) * scaleX),
    y: Math.round((event.clientY - bounds.top) * scaleY),
  };
}

function normalizeBox(start, end) {
  const x = Math.min(start.x, end.x);
  const y = Math.min(start.y, end.y);
  return [
    Math.max(0, x),
    Math.max(0, y),
    Math.max(1, Math.abs(end.x - start.x)),
    Math.max(1, Math.abs(end.y - start.y)),
  ];
}

function clampBox(box) {
  let [x, y, width, height] = box;
  const maxWidth = canvas.width || 1;
  const maxHeight = canvas.height || 1;
  width = Math.max(8, width);
  height = Math.max(8, height);
  x = Math.min(Math.max(0, x), Math.max(0, maxWidth - width));
  y = Math.min(Math.max(0, y), Math.max(0, maxHeight - height));
  width = Math.min(width, maxWidth - x);
  height = Math.min(height, maxHeight - y);
  return [Math.round(x), Math.round(y), Math.round(width), Math.round(height)];
}

function rectOf(space) {
  return [space.x, space.y, space.w, space.h];
}

function clampPoint(point) {
  return {
    x: Math.min(Math.max(0, Math.round(point.x)), canvas.width || 0),
    y: Math.min(Math.max(0, Math.round(point.y)), canvas.height || 0),
  };
}

function rectToQuad(box) {
  const [x, y, width, height] = box;
  return [
    [x, y],
    [x + width, y],
    [x + width, y + height],
    [x, y + height],
  ];
}

function turn(origin, end, point) {
  return (end[0] - origin[0]) * (point[1] - origin[1]) - (end[1] - origin[1]) * (point[0] - origin[0]);
}

function edgesCross(start, end, otherStart, otherEnd) {
  const first = turn(start, end, otherStart) * turn(start, end, otherEnd);
  const second = turn(otherStart, otherEnd, start) * turn(otherStart, otherEnd, end);
  return first < 0 && second < 0;
}

function quadCrosses(quad) {
  return (
    Array.isArray(quad) &&
    quad.length === 4 &&
    (edgesCross(quad[0], quad[1], quad[2], quad[3]) ||
      edgesCross(quad[1], quad[2], quad[3], quad[0]))
  );
}

function uncrossQuad(quad) {
  if (!quadCrosses(quad)) return quad;
  const centerX = quad.reduce((sum, point) => sum + Number(point[0]), 0) / 4;
  const centerY = quad.reduce((sum, point) => sum + Number(point[1]), 0) / 4;
  const ordered = quad
    .map((point) => [Number(point[0]), Number(point[1])])
    .sort(
      (first, second) =>
        Math.atan2(first[1] - centerY, first[0] - centerX) -
        Math.atan2(second[1] - centerY, second[0] - centerX)
    );
  let start = 0;
  ordered.forEach((point, index) => {
    const best = ordered[start];
    if (point[1] < best[1] || (point[1] === best[1] && point[0] < best[0])) start = index;
  });
  return ordered.slice(start).concat(ordered.slice(0, start));
}

function quadOf(space) {
  if (Array.isArray(space.quad) && space.quad.length === 4) {
    return uncrossQuad(space.quad.map((point) => [Number(point[0]), Number(point[1])]));
  }
  return rectToQuad(rectOf(space));
}

function applyQuad(space, quad) {
  const points = uncrossQuad(
    quad.map((point) => [Math.round(point[0]), Math.round(point[1])])
  );
  const xs = points.map((point) => point[0]);
  const ys = points.map((point) => point[1]);
  const x = Math.min(...xs);
  const y = Math.min(...ys);
  space.quad = points;
  space.x = x;
  space.y = y;
  space.w = Math.max(1, Math.max(...xs) - x);
  space.h = Math.max(1, Math.max(...ys) - y);
}

function assignRect(space, box) {
  applyQuad(space, rectToQuad(box));
}

function translateQuad(quad, dx, dy) {
  return quad.map(([x, y]) => [x + dx, y + dy]);
}

function clampQuad(quad) {
  const xs = quad.map((point) => point[0]);
  const ys = quad.map((point) => point[1]);
  let dx = 0;
  let dy = 0;
  if (Math.min(...xs) < 0) dx = -Math.min(...xs);
  if (Math.min(...ys) < 0) dy = -Math.min(...ys);
  if (Math.max(...xs) > canvas.width) dx = canvas.width - Math.max(...xs);
  if (Math.max(...ys) > canvas.height) dy = canvas.height - Math.max(...ys);
  return translateQuad(quad, dx, dy);
}

function pointInQuad(quad, point) {
  const shape = new Path2D();
  shape.moveTo(quad[0][0], quad[0][1]);
  for (let index = 1; index < 4; index += 1) {
    shape.lineTo(quad[index][0], quad[index][1]);
  }
  shape.closePath();
  return context.isPointInPath(shape, point.x, point.y);
}

function nextSpaceId() {
  const ids = previewSpaces.map((space) => Number(space.id) || 0);
  return Math.max(0, ...ids) + 1;
}

function stallContains(box, point, padAmount = 0) {
  const [x, y, width, height] = box;
  return (
    point.x >= x - padAmount &&
    point.x <= x + width + padAmount &&
    point.y >= y - padAmount &&
    point.y <= y + height + padAmount
  );
}

function handleAt(space, point) {
  const quad = quadOf(space);
  for (let index = 0; index < 4; index += 1) {
    const [handleX, handleY] = quad[index];
    if (
      Math.abs(point.x - handleX) <= HANDLE_SIZE &&
      Math.abs(point.y - handleY) <= HANDLE_SIZE
    ) {
      return index;
    }
  }
  if (pointInQuad(quad, point)) return "move";
  return null;
}

function hitTestStall(point) {
  if (selectedEditIndex != null && previewSpaces[selectedEditIndex]) {
    const handle = handleAt(previewSpaces[selectedEditIndex], point);
    if (handle !== null) return { index: selectedEditIndex, handle };
  }

  for (let index = previewSpaces.length - 1; index >= 0; index -= 1) {
    const handle = handleAt(previewSpaces[index], point);
    if (handle !== null) return { index, handle };
  }

  return null;
}

function resizedBox(origin, handle, point) {
  const [x, y, width, height] = origin;
  const right = x + width;
  const bottom = y + height;
  const left = handle.includes("w") ? point.x : x;
  const top = handle.includes("n") ? point.y : y;
  const newRight = handle.includes("e") ? point.x : right;
  const newBottom = handle.includes("s") ? point.y : bottom;
  return clampBox(normalizeBox({ x: left, y: top }, { x: newRight, y: newBottom }));
}

function cursorForHandle(handle) {
  if (handle === "move") return "grab";
  if (handle === 0 || handle === 2) return "nwse-resize";
  if (handle === 1 || handle === 3) return "nesw-resize";
  return "crosshair";
}

function drawHandle(x, y) {
  const size = 12;
  context.fillStyle = "#ffbf1f";
  context.strokeStyle = "#0f130e";
  context.lineWidth = 2;
  context.fillRect(x - size / 2, y - size / 2, size, size);
  context.strokeRect(x - size / 2, y - size / 2, size, size);
}

function renderRowCountFields() {
  const showCounts = step === 0 && rows.length > 0;
  rowCountFields.hidden = !showCounts;
  if (!showCounts) {
    rowCountFields.replaceChildren();
    return;
  }

  const inputs = [...rowCountFields.querySelectorAll("input")];
  if (inputs.length === rows.length) return;

  rowCountFields.replaceChildren();
  rows.forEach((row, index) => {
    const label = document.createElement("label");
    label.className = "row-count";
    label.textContent = `Row ${index + 1} spaces`;
    const input = document.createElement("input");
    input.id = `row-count-${index}`;
    input.type = "number";
    input.min = "1";
    input.step = "1";
    input.value = rowCounts[index] || "";
    input.addEventListener("input", () => {
      rowCounts[index] = input.value;
    });
    label.appendChild(input);
    rowCountFields.appendChild(label);
  });
}

function updateEditorChrome() {
  const editing = step === 1;
  const hasSelection = editing && selectedEditIndex != null;
  deleteBtn.hidden = !hasSelection;
  duplicateBtn.hidden = !hasSelection;
  thresholdField.hidden = !hasSelection;
  undoBtn.hidden = step !== 0;
  autoBtn.hidden = step !== 0;
  aiBtn.hidden = step !== 0;

  if (hasSelection) {
    const space = previewSpaces[selectedEditIndex];
    spaceThreshold.value = space.threshold == null ? "" : String(space.threshold);
    drawHint.textContent = `Space ${space.id} selected. Drag a corner to follow the painted stall.`;
  } else if (editing) {
    drawHint.textContent = `Drag a space to move it, or click four corners to add one. ${previewSpaces.length} spaces`;
  } else if (pendingPoints.length) {
    drawHint.textContent = `Click corner ${pendingPoints.length + 1} of 4`;
  }

  renderRowCountFields();
}

function drawBox(box, color, label) {
  drawQuad(rectToQuad(box), color, label);
}

function drawQuad(quad, color, label) {
  if (!quad || quad.length < 2) return;
  context.beginPath();
  context.moveTo(quad[0][0], quad[0][1]);
  for (let index = 1; index < quad.length; index += 1) {
    context.lineTo(quad[index][0], quad[index][1]);
  }
  context.closePath();
  context.fillStyle = color.replace(")", ", 0.18)").replace("rgb", "rgba");
  context.strokeStyle = color;
  context.lineWidth = 3;
  context.fill();
  context.stroke();

  if (label) {
    context.fillStyle = "#f3efe4";
    context.font = "20px 'IBM Plex Mono', monospace";
    context.fillText(label, quad[0][0] + 8, quad[0][1] + 24);
  }
}

function scaleSpacesToPhoto(spaces, referenceWidth, referenceHeight) {
  const copies = spaces.map((space) => ({ ...space }));
  if (!lotPhoto || !referenceWidth || !referenceHeight) return copies;

  const scaleX = lotPhoto.naturalWidth / referenceWidth;
  const scaleY = lotPhoto.naturalHeight / referenceHeight;
  if (Math.abs(scaleX - 1) < 0.0001 && Math.abs(scaleY - 1) < 0.0001) return copies;

  return copies.map((space) => {
    const scaled = {
      ...space,
      x: Math.round(space.x * scaleX),
      y: Math.round(space.y * scaleY),
      w: Math.max(1, Math.round(space.w * scaleX)),
      h: Math.max(1, Math.round(space.h * scaleY)),
    };
    if (Array.isArray(space.quad)) {
      scaled.quad = space.quad.map(([x, y]) => [
        Math.round(x * scaleX),
        Math.round(y * scaleY),
      ]);
    }
    return scaled;
  });
}

function redrawSetup() {
  if (!lotPhoto) return;

  canvas.width = lotPhoto.naturalWidth;
  canvas.height = lotPhoto.naturalHeight;
  fitStage(setupStage, canvas.width, canvas.height);
  context.drawImage(lotPhoto, 0, 0);

  if (step === 0) {
    rows.forEach((row, index) => {
      const quad = uncrossQuad(row.quad || rectToQuad(row));
      drawQuad(quad, "rgb(110, 176, 255)", `ROW ${index + 1}`);
    });
    pendingPoints.forEach((point, index) => {
      drawHandle(point.x, point.y);
      context.fillStyle = "#f3efe4";
      context.font = "18px 'IBM Plex Mono', monospace";
      context.fillText(String(index + 1), point.x + 10, point.y - 8);
    });
    if (pendingPoints.length >= 2) {
      drawQuad(
        pendingPoints.map((point) => [point.x, point.y]),
        "rgb(243, 239, 228)"
      );
    }
  }

  if (step === 1) {
    previewSpaces.forEach((space, index) => {
      const selected = index === selectedEditIndex;
      const quad = quadOf(space);
      drawQuad(
        quad,
        selected ? "rgb(255, 191, 31)" : "rgb(62, 224, 160)",
        String(space.id)
      );
      if (selected) {
        quad.forEach(([x, y]) => drawHandle(x, y));
      }
    });
    pendingPoints.forEach((point, index) => {
      drawHandle(point.x, point.y);
      context.fillStyle = "#f3efe4";
      context.font = "18px 'IBM Plex Mono', monospace";
      context.fillText(String(index + 1), point.x + 10, point.y - 8);
    });
  }

  if (drawing) drawBox(drawing, "rgb(243, 239, 228)");
  updateEditorChrome();
}

function setStep(nextStep) {
  step = nextStep;
  const copy = STEP_COPY[step];
  setupTitle.textContent = copy.title;
  setupHelp.textContent = copy.help;
  drawHint.textContent = copy.hint;
  nextBtn.textContent = copy.next;
  setupSteps.forEach((item, index) => {
    item.classList.toggle("is-active", index === step);
  });
  backBtn.disabled = step === 0 && !editingExisting;
  nextBtn.classList.add("solid");
  nextBtn.classList.remove("ghost");
  canvas.style.pointerEvents = lotPhoto ? "auto" : "none";
  if (step !== 1) selectedEditIndex = null;
  redrawSetup();
  updateEditorChrome();
}

function capturePointer(event) {
  try {
    canvas.setPointerCapture(event.pointerId);
  } catch (error) {
    // Later pointer events still update the box when capture is unavailable.
  }
}

function beginDraw(event) {
  if (!lotPhoto) return;
  if (step === 1) {
    beginEdit(event);
    return;
  }

  capturePointer(event);
  drawStart = canvasPoint(event);
  drawing = [drawStart.x, drawStart.y, 1, 1];
  redrawSetup();
}

function beginEdit(event) {
  const point = canvasPoint(event);
  const hit = hitTestStall(point);

  capturePointer(event);

  if (hit) {
    selectedEditIndex = hit.index;
    editAction = hit.handle;
    editStart = point;
    editOrigin = quadOf(previewSpaces[hit.index]);
    drawing = null;
    drawStart = null;
    pendingPoints = [];
    canvas.style.cursor = editAction === "move" ? "grabbing" : cursorForHandle(editAction);
    redrawSetup();
    return;
  }

  selectedEditIndex = null;
  editAction = null;
  drawStart = point;
  drawing = [point.x, point.y, 1, 1];
  canvas.style.cursor = "crosshair";
  redrawSetup();
}

function moveDraw(event) {
  const point = canvasPoint(event);

  if (step === 1 && !drawStart && (editAction === null || editAction === undefined)) {
    const hover = hitTestStall(point);
    canvas.style.cursor = hover ? cursorForHandle(hover.handle) : "crosshair";
  }

  if (step === 1 && editAction !== null && editAction !== undefined && editOrigin) {
    const dx = point.x - editStart.x;
    const dy = point.y - editStart.y;
    if (editAction === "move") {
      applyQuad(
        previewSpaces[selectedEditIndex],
        clampQuad(translateQuad(editOrigin, dx, dy))
      );
    } else {
      const next = editOrigin.map((corner) => corner.slice());
      next[editAction] = [point.x, point.y];
      applyQuad(previewSpaces[selectedEditIndex], clampQuad(next));
    }
    redrawSetup();
    return;
  }

  if (!drawStart) return;
  drawing = normalizeBox(drawStart, point);
  redrawSetup();
}

function finishPendingQuad() {
  const quad = uncrossQuad(pendingPoints.map((point) => [point.x, point.y]));
  pendingPoints = [];
  if (step === 0) {
    rows.push({ quad });
    rowCounts.push("");
    previewSpaces = [];
    return;
  }
  const space = { id: nextSpaceId() };
  applyQuad(space, quad);
  previewSpaces.push(space);
  selectedEditIndex = previewSpaces.length - 1;
}

function endDraw(event) {
  if (step === 1 && editAction !== null && editAction !== undefined) {
    editAction = null;
    editStart = null;
    editOrigin = null;
    canvas.style.cursor = "grab";
    redrawSetup();
    return;
  }

  if (!drawStart) return;
  const point = clampPoint(canvasPoint(event));
  const box = normalizeBox(drawStart, point);
  drawStart = null;
  drawing = null;

  if (box[2] < 12 || box[3] < 12) {
    pendingPoints.push(point);
    if (pendingPoints.length === 4) finishPendingQuad();
    redrawSetup();
    return;
  }

  const clamped = clampBox(box);
  const quad = rectToQuad(clamped);
  if (step === 0) {
    rows.push({ quad });
    rowCounts.push("");
    previewSpaces = [];
    pendingPoints = [];
  } else if (step === 1) {
    const space = { id: nextSpaceId() };
    applyQuad(space, quad);
    previewSpaces.push(space);
    selectedEditIndex = previewSpaces.length - 1;
    pendingPoints = [];
  }

  redrawSetup();
}

function readRowCounts() {
  return rows.map((row, index) => {
    const input = document.getElementById(`row-count-${index}`);
    const raw = input ? input.value : rowCounts[index];
    const value = Number(raw);
    if (!Number.isInteger(value) || value <= 0) {
      throw new Error(`Enter a positive whole number of spaces for row ${index + 1}.`);
    }
    return value;
  });
}

async function goNext() {
  try {
    nextBtn.disabled = true;

    if (step === 0) {
      if (!lotPhoto) throw new Error("Choose an image or video before marking rows.");
      if (!rows.length) throw new Error("Draw at least one parking row.");
      const counts = readRowCounts();
      const payload = await fetchJSON("/api/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          rows,
          counts,
          image_width: canvas.width,
          image_height: canvas.height,
        }),
      });
      previewSpaces = payload.spaces;
      selectedEditIndex = null;
      setStep(1);
      return;
    }

    if (!previewSpaces.length) {
      throw new Error("Add at least one parking space first.");
    }

    await fetchJSON("/api/spaces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        spaces: previewSpaces,
        reference_width: lotPhoto.naturalWidth,
        reference_height: lotPhoto.naturalHeight,
        default_threshold: Number(edgeThresholdInput.value),
      }),
    });

    editingExisting = false;
    selectedEditIndex = null;
    show("live");
    await refreshLive();
  } catch (error) {
    setupHelp.textContent = error.message;
  } finally {
    nextBtn.disabled = false;
  }
}

function goBack() {
  if (step === 1) {
    selectedEditIndex = null;
    if (editingExisting) {
      editingExisting = false;
      show("live");
      refreshLive();
      return;
    }
    previewSpaces = [];
    pendingPoints = [];
    setStep(0);
  }
}

function deleteSelectedStall() {
  if (step !== 1 || selectedEditIndex == null) return;
  previewSpaces.splice(selectedEditIndex, 1);
  selectedEditIndex = null;
  redrawSetup();
}

function duplicateSelected() {
  if (step !== 1 || selectedEditIndex == null) return;
  const source = previewSpaces[selectedEditIndex];
  const copy = { id: nextSpaceId() };
  applyQuad(copy, clampQuad(translateQuad(quadOf(source), 16, 16)));
  if (source.threshold != null) copy.threshold = source.threshold;
  previewSpaces.push(copy);
  selectedEditIndex = previewSpaces.length - 1;
  redrawSetup();
}

function nudgeSelected(dx, dy) {
  if (step !== 1 || selectedEditIndex == null) return;
  const space = previewSpaces[selectedEditIndex];
  applyQuad(space, clampQuad(translateQuad(quadOf(space), dx, dy)));
  redrawSetup();
}

async function editCurrentStalls() {
  try {
    const payload = await fetchJSON("/api/spaces");
    if (!payload.spaces || !payload.spaces.length) {
      throw new Error("No saved spaces to edit yet.");
    }

    previewSpaces = scaleSpacesToPhoto(
      payload.spaces,
      payload.reference_width,
      payload.reference_height
    );
    rows = [];
    rowCounts = [];
    selectedEditIndex = null;
    editingExisting = true;
    show("setup");
    setStep(1);
    setupHelp.textContent = `Editing ${payload.count} spaces. Drag to move, duplicate one onto another row, then start monitoring.`;
  } catch (error) {
    suggestion.textContent = error.message;
  }
}

function undoRow() {
  if (pendingPoints.length) {
    pendingPoints.pop();
    redrawSetup();
    return;
  }
  rows.pop();
  rowCounts.pop();
  previewSpaces = [];
  redrawSetup();
}

function setDetectBusy(busy) {
  autoBtn.disabled = busy;
  autoLiveBtn.disabled = busy;
  aiBtn.disabled = busy;
  aiLiveBtn.disabled = busy;
}

async function autoDetect() {
  return detectStalls("auto");
}

async function aiDetect() {
  return detectStalls("ai");
}

async function detectStalls(kind) {
  const fromLive = liveView.hidden === false;
  const usingAi = kind === "ai";
  try {
    setDetectBusy(true);
    show("setup");
    setStep(0);
    const layout = selectedLotLayout();
    setupHelp.textContent = usingAi
      ? `Asking Groq to mark painted stalls on this ${layout} lot…`
      : `Scanning this ${layout} lot for painted stalls…`;

    const payload = await fetchJSON(usingAi ? "/api/ai-detect" : "/api/autodetect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(
        usingAi
          ? { api_key: groqKeyInput.value.trim(), layout }
          : { layout }
      ),
    });

    previewSpaces = payload.spaces;
    rows = [];
    rowCounts = [];
    pendingPoints = [];
    selectedEditIndex = null;
    editingExisting = fromLive;
    show("setup");
    setStep(1);
    setupHelp.textContent = `Found ${payload.count} stalls. Delete any box that is not a parking space, then save.`;
    if (usingAi) markSavedApiKey(payload.has_ai_key);
  } catch (error) {
    show("setup");
    setStep(0);
    setupHelp.textContent = error.message;
    drawHint.textContent = "Draw each parking row instead";
  } finally {
    setDetectBusy(false);
  }
}

function markSavedApiKey(saved) {
  if (!saved) return;
  groqKeyInput.value = "";
  groqKeyInput.placeholder = "Saved on this computer";
}

function setLiveStatus(kind, label) {
  livePill.className = `pill ${kind}`;
  livePill.textContent = label;
}

function fileName(path) {
  if (!path) return "No file";
  const parts = String(path).split(/[/\\]/);
  return parts[parts.length - 1] || "No file";
}

function describeSource(state) {
  if (!state || state.source_type == null) return "No input selected";
  if (state.source_type === "camera") return "Camera unavailable";
  if (state.source_type === "image") return `Image · ${fileName(state.input_path)}`;
  if (state.source_type === "video") {
    const mode = state.replay ? "Video replay" : "Video";
    return `${mode} · ${fileName(state.input_path)}`;
  }
  return "No input selected";
}

function applySourceLabel(state) {
  const label = describeSource(state);
  sourcePill.textContent = state?.source_type === "camera" ? "Camera" : label.split(" · ")[0];
  sourceLine.textContent = label;
  inputKind.textContent = state?.camera_available
    ? label
    : `${label}. A camera is not required.`;
}

function formatObserved(iso, state) {
  if (!iso) return "No observation yet";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "No observation yet";
  const clockText = date.toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
  });
  const processing = state?.processing_state;
  if (processing === "stopped" || processing === "completed" || processing === "error") {
    return `Last observed ${clockText}`;
  }
  return `Observed ${clockText}`;
}

function cleanStatus(status) {
  if (KNOWN_STATUSES.has(status)) return status;
  if (status === "Open") return "AVAILABLE";
  if (status === "Occupied") return "OCCUPIED";
  return "UNKNOWN";
}

function displayCount(value) {
  if (value == null || value === "") return "—";
  const number = Number(value);
  return Number.isFinite(number) ? String(number) : "—";
}

function countsFromStatus(status) {
  const spaces = status?.spaces;
  if (!Array.isArray(spaces) || spaces.length === 0) {
    return {
      available: status ? status.available : null,
      occupied: status ? status.occupied : null,
      unknown: status ? status.unknown : null,
      total: status ? status.total : null,
    };
  }

  const counts = { available: 0, occupied: 0, unknown: 0, total: spaces.length };
  spaces.forEach((space) => {
    const name = cleanStatus(space.status);
    if (name === "AVAILABLE") counts.available += 1;
    else if (name === "OCCUPIED") counts.occupied += 1;
    else counts.unknown += 1;
  });
  return counts;
}

function firstAvailable(spaces) {
  return spaces.find((space) => cleanStatus(space.status) === "AVAILABLE") || null;
}

function prettyStatus(status) {
  const name = cleanStatus(status);
  if (name === "AVAILABLE") return "Available";
  if (name === "OCCUPIED") return "Occupied";
  return "Unknown";
}

function selectStall(spaceId, status) {
  selectedStall = Number(spaceId);
  if (status) {
    renderOverlay(status);
    renderBoard(status, true);
  }
}

function renderOverlay(status) {
  const width = status.frame_width || lotPhoto?.naturalWidth || 1100;
  const height = status.frame_height || lotPhoto?.naturalHeight || 720;
  const spaces = status.spaces || [];
  const suggested = firstAvailable(spaces);
  fitStage(liveStage, width, height);
  lotOverlay.setAttribute("viewBox", `0 0 ${width} ${height}`);
  lotOverlay.replaceChildren();

  spaces.forEach((space) => {
    const statusName = cleanStatus(space.status);
    const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
    const suggestedSpace = suggested && Number(suggested.id) === Number(space.id);
    const selected = selectedStall === Number(space.id);
    if (suggestedSpace) group.classList.add("is-suggested");
    if (selected) group.classList.add("is-selected");
    group.dataset.space = String(space.id);

    const mark = [statusName.toLowerCase()];
    if (suggestedSpace) mark.push("is-suggested");
    if (selected) mark.push("is-selected");

    const quad = uncrossQuad(
      Array.isArray(space.quad) && space.quad.length === 4
        ? space.quad
        : rectToQuad([space.x, space.y, space.w, space.h])
    );
    const polygon = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    polygon.setAttribute("class", `stall-hit ${mark.join(" ")}`);
    polygon.setAttribute(
      "points",
      quad.map((point) => `${point[0]},${point[1]}`).join(" ")
    );

    const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
    title.textContent = `Space ${space.id}: ${prettyStatus(statusName)}`;

    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("class", "stall-label");
    text.setAttribute("x", Number(quad[0][0]) + 6);
    text.setAttribute("y", Number(quad[0][1]) + 16);
    text.textContent = String(space.id);

    group.append(title, polygon, text);
    group.addEventListener("click", () => {
      selectStall(space.id, status);
    });
    lotOverlay.appendChild(group);
  });
}

function renderBoard(status, scrollSelected = false) {
  stallBoard.replaceChildren();
  if (!status) return;

  const spaces = (status.spaces || [])
    .map((space) => ({ ...space, status: cleanStatus(space.status) }))
    .filter((space) => currentFilter === "all" || space.status === currentFilter);
  const suggested = firstAvailable(status.spaces || []);

  if (!spaces.length) {
    const empty = document.createElement("li");
    empty.className = "stall-empty";
    empty.textContent = currentFilter === "all" ? "No spaces to show yet." : "No spaces match this filter.";
    stallBoard.appendChild(empty);
    return;
  }

  spaces.forEach((space) => {
    const item = document.createElement("li");
    const suggestedSpace = suggested && Number(suggested.id) === Number(space.id);
    const selected = selectedStall === Number(space.id);
    if (suggestedSpace) item.classList.add("is-suggested");
    if (selected) item.classList.add("is-selected");

    const number = document.createElement("span");
    number.className = "stall-no";
    number.textContent = pad(space.id);

    const state = document.createElement("span");
    state.className = `stall-state ${space.status.toLowerCase()}`;
    state.textContent = prettyStatus(space.status);

    const hint = document.createElement("span");
    hint.className = "stall-hint";
    hint.textContent = suggestedSpace ? "Park here" : "";

    item.append(number, state, hint);
    item.addEventListener("click", () => selectStall(space.id, lastStatus));
    stallBoard.appendChild(item);
    if (selected && scrollSelected) item.scrollIntoView({ block: "nearest" });
  });
}

function lotHeading(state) {
  const processing = state?.processing_state;
  if (processing === "snapshot") return "Static snapshot";
  if (processing === "completed") return "Final video results";
  if (processing === "stopped") return "Stopped video results";
  if (processing === "error") return "Results unavailable";
  if (processing === "running" && state.replay) return "Video replay";
  if (processing === "running") return "Video processing";
  return "Parking lot";
}

function suggestionFor(status, state) {
  const processing = state?.processing_state;
  if (processing === "error") {
    return state.error || status?.error || "Processing failed.";
  }

  const spaces = status?.spaces || [];
  const openStall = firstAvailable(spaces);
  if (processing === "snapshot") {
    const extra = openStall ? ` Space ${pad(openStall.id)} is available.` : "";
    return `Static snapshot from an image. This is not a live feed.${extra}`;
  }
  if (processing === "stopped") {
    return "Video processing is stopped. These are the last results.";
  }
  if (processing === "completed") {
    return "The video finished. These are the final results.";
  }
  if (processing === "running" && state.replay) {
    return openStall
      ? `Replay running. Space ${pad(openStall.id)} is available.`
      : "Replay running. Spaces stay unknown until the result is stable.";
  }
  if (processing === "running") {
    if (status && status.total > 0 && status.unknown === status.total) {
      return "Processing the video. Spaces stay unknown until the result is stable.";
    }
    if (openStall) return `Processing the video. Space ${pad(openStall.id)} is available.`;
    if (status && status.available === 0 && status.total > 0) {
      return "Processing the video. No space is marked available.";
    }
    return "Processing the video.";
  }
  return "Choose an image or video to begin.";
}

function renderLive(status, state) {
  const counts = countsFromStatus(status);
  if (status) status = { ...status, ...counts };
  lastStatus = status;
  const available = counts.available;
  const occupied = counts.occupied;
  const unknown = counts.unknown;
  const total = Number(counts.total);
  const availableNumber = Number(available);
  const ratio =
    Number.isFinite(total) && total > 0 && Number.isFinite(availableNumber)
      ? availableNumber / total
      : 0;

  availableCount.textContent = displayCount(available);
  occupiedCount.textContent = displayCount(occupied);
  unknownCount.textContent = displayCount(unknown);
  ringFill.style.strokeDasharray = String(RING_LENGTH);
  ringFill.style.strokeDashoffset = String(RING_LENGTH * (1 - ratio));
  if (Number.isFinite(total) && total > 0 && Number.isFinite(availableNumber)) {
    openPercent.textContent = `${Math.round(ratio * 100)}%`;
    capacityLine.textContent = `${availableNumber} of ${total} spaces open`;
  } else {
    openPercent.textContent = "—";
    capacityLine.textContent = "No spaces yet";
  }
  updatedAt.textContent = formatObserved(status?.observed_at, state);
  lotTitle.textContent = lotHeading(state);
  applySourceLabel(state);
  suggestion.textContent = suggestionFor(status, state);
  stopBtn.hidden = !(state?.source_type === "video" && state?.processing_state === "running");

  const processing = state?.processing_state;
  if (processing === "snapshot") setLiveStatus("snapshot", "Snapshot");
  else if (processing === "running" && state.replay) setLiveStatus("replay", "Replay");
  else if (processing === "running") setLiveStatus("running", "Running");
  else if (processing === "stopped") setLiveStatus("stopped", "Stopped");
  else if (processing === "completed") setLiveStatus("completed", "Final");
  else if (processing === "error") setLiveStatus("error", "Error");
  else setLiveStatus("waiting", "Waiting");

  const imageStamp = status?.observed_at || status?.published_at || "none";
  const liveSrc = state?.has_live_image
    ? `/lot_live.jpg?t=${encodeURIComponent(imageStamp)}`
    : `/lot_frame.jpg?t=${encodeURIComponent(imageStamp)}`;
  if (state?.has_live_image || state?.has_frame) {
    if (!lotImage.src.includes(encodeURIComponent(imageStamp))) {
      lotImage.src = liveSrc;
    }
  }

  if (status && Array.isArray(status.spaces)) renderOverlay(status);
  renderBoard(status);
}

async function refreshLive() {
  try {
    const state = await fetchJSON("/api/state");
    applySourceLabel(state);
    if (!setupView.hidden) return;

    if (!state.has_spaces) {
      show("setup");
      setStep(0);
      return;
    }

    show("live");
    let status = null;
    if (state.has_status) {
      status = await fetchJSON(`/status.json?t=${Date.now()}`);
    }
    renderLive(status, state);
  } catch (error) {
    setLiveStatus("offline", "Offline");
    suggestion.textContent = `Connection failed. ${error.message}`;
  }
}

async function resetLot() {
  const confirmed = window.confirm(
    "Recalibrate the lot? This clears saved space boxes so you can mark them again."
  );
  if (!confirmed) return;

  await fetchJSON("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: "{}",
  });

  rows = [];
  rowCounts = [];
  pendingPoints = [];
  previewSpaces = [];
  selectedEditIndex = null;
  editingExisting = false;
  lastStatus = null;
  stallBoard.replaceChildren();
  lotOverlay.replaceChildren();
  availableCount.textContent = "—";
  occupiedCount.textContent = "—";
  unknownCount.textContent = "—";
  show("setup");
  setStep(0);
  redrawSetup();
}

async function useSelectedInput(event) {
  event.preventDefault();
  inputError.textContent = "";
  useInputBtn.disabled = true;
  try {
    const state = await fetchJSON("/api/input", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        path: inputPath.value.trim(),
        replay: replayToggle.checked,
        edge_threshold: Number(edgeThresholdInput.value),
        stable_frames: Number(stableFramesInput.value),
        layout: selectedLotLayout(),
      }),
    });
    applyStateToForm(state);
    applySourceLabel(state);
    if (state.error) {
      inputError.textContent = state.error;
      setLiveStatus("error", "Error");
      show("setup");
      return;
    }
    if (state.has_frame) {
      lotPhoto = await loadLotPhoto();
      redrawSetup();
    }
    if (state.has_spaces && state.processing_state !== "idle") {
      show("live");
      await refreshLive();
      return;
    }
    show("setup");
    setStep(0);
    setupHelp.textContent = "File ready. Click the four corners of each parking row.";
  } catch (error) {
    inputError.textContent = error.message;
  } finally {
    useInputBtn.disabled = false;
  }
}

function applyStateToForm(state) {
  if (!state) return;
  if (state.input_path) inputPath.value = state.input_path;
  replayToggle.checked = Boolean(state.replay_enabled);
  if (state.edge_threshold != null) edgeThresholdInput.value = state.edge_threshold;
  if (state.stable_frames != null) stableFramesInput.value = state.stable_frames;
  inputError.textContent = state.error || "";
  if (state.has_ai_key) markSavedApiKey(true);
  if (state.lot_layout) setLotLayout(state.lot_layout);
}

function fillInputList(inputs) {
  inputList.replaceChildren();
  const blank = document.createElement("option");
  blank.value = "";
  blank.textContent = "Files in data/";
  inputList.appendChild(blank);
  (inputs || []).forEach((item) => {
    const option = document.createElement("option");
    option.value = item.path;
    option.textContent = `${item.name} (${item.source_type})`;
    inputList.appendChild(option);
  });
}

function showInputSetup() {
  show("setup");
  setStep(0);
  setupHelp.textContent =
    "Choose a local image or video. Drawing a row does not require a camera.";
}

async function stopVideo() {
  try {
    await fetchJSON("/api/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    await refreshLive();
  } catch (error) {
    setLiveStatus("offline", "Offline");
    suggestion.textContent = `Connection failed. ${error.message}`;
  }
}

document.querySelectorAll(".filter").forEach((button) => {
  button.addEventListener("click", () => {
    currentFilter = button.dataset.filter;
    document.querySelectorAll(".filter").forEach((item) => {
      item.classList.toggle("is-active", item === button);
    });
    renderBoard(lastStatus);
  });
});

spaceThreshold.addEventListener("input", () => {
  if (step !== 1 || selectedEditIndex == null) return;
  const raw = spaceThreshold.value.trim();
  if (raw === "") {
    delete previewSpaces[selectedEditIndex].threshold;
    return;
  }
  const value = Number(raw);
  if (Number.isFinite(value) && value >= 0 && value <= 1) {
    previewSpaces[selectedEditIndex].threshold = value;
  }
});

inputList.addEventListener("change", () => {
  if (inputList.value) inputPath.value = inputList.value;
});

canvas.addEventListener("pointerdown", beginDraw);
canvas.addEventListener("pointermove", moveDraw);
canvas.addEventListener("pointerup", endDraw);
canvas.addEventListener("pointercancel", endDraw);
nextBtn.addEventListener("click", goNext);
backBtn.addEventListener("click", goBack);
undoBtn.addEventListener("click", undoRow);
deleteBtn.addEventListener("click", deleteSelectedStall);
duplicateBtn.addEventListener("click", duplicateSelected);
autoBtn.addEventListener("click", autoDetect);
autoLiveBtn.addEventListener("click", autoDetect);
aiBtn.addEventListener("click", aiDetect);
aiLiveBtn.addEventListener("click", aiDetect);
editLiveBtn.addEventListener("click", editCurrentStalls);
resetBtn.addEventListener("click", resetLot);
stopBtn.addEventListener("click", stopVideo);
changeInputBtn.addEventListener("click", showInputSetup);
inputForm.addEventListener("submit", useSelectedInput);
document.querySelectorAll('input[name="lot-layout"]').forEach((input) => {
  input.addEventListener("change", () => setLotLayout(input.value));
});

document.addEventListener("keydown", (event) => {
  if (event.target.matches("input, textarea, select")) return;
  if (step !== 1) return;
  if (event.key === "Backspace" || event.key === "Delete") {
    event.preventDefault();
    deleteSelectedStall();
    return;
  }

  const amount = event.shiftKey ? 8 : 1;
  if (event.key === "ArrowLeft") {
    event.preventDefault();
    nudgeSelected(-amount, 0);
  }
  if (event.key === "ArrowRight") {
    event.preventDefault();
    nudgeSelected(amount, 0);
  }
  if (event.key === "ArrowUp") {
    event.preventDefault();
    nudgeSelected(0, -amount);
  }
  if (event.key === "ArrowDown") {
    event.preventDefault();
    nudgeSelected(0, amount);
  }
});

async function start() {
  tickClock();
  setInterval(tickClock, 1000);
  show("setup");
  setStep(0);

  try {
    const state = await fetchJSON("/api/state");
    applyStateToForm(state);
    applySourceLabel(state);
    const inputs = await fetchJSON("/api/inputs");
    fillInputList(inputs.inputs);

    if (state.has_frame) {
      try {
        lotPhoto = await loadLotPhoto();
        redrawSetup();
      } catch (error) {
        setupHelp.textContent = error.message;
      }
    }

    const visibleResult = ["snapshot", "running", "stopped", "completed", "error"].includes(
      state.processing_state
    );
    if (state.has_spaces && visibleResult && (state.processing_state !== "error" || state.has_status)) {
      show("live");
      await refreshLive();
    } else if (state.error) {
      inputError.textContent = state.error;
      setLiveStatus("error", "Error");
    }

    pollTimer = setInterval(refreshLive, POLL_MS);
  } catch (error) {
    setupHelp.textContent = error.message;
    setLiveStatus("offline", "Offline");
    suggestion.textContent = `Connection failed. ${error.message}`;
  }
}

start();
