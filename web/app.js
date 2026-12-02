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
const drawLiveBtn = document.getElementById("draw-live-btn");
const groqKeyInput = document.getElementById("groq-key");
const deleteBtn = document.getElementById("delete-btn");
const duplicateBtn = document.getElementById("duplicate-btn");
const editLiveBtn = document.getElementById("edit-live-btn");
const developerPanel = document.getElementById("developer-panel");
const liveThresholdInput = document.getElementById("live-threshold");
const liveStableInput = document.getElementById("live-stable");
const liveSpaceField = document.getElementById("live-space-field");
const liveSpaceId = document.getElementById("live-space-id");
const liveSpaceThreshold = document.getElementById("live-space-threshold");
const liveSpaceScore = document.getElementById("live-space-score");
const boxesBtn = document.getElementById("boxes-btn");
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
const unknownStat = document.getElementById("unknown-stat");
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
const stageEmpty = document.getElementById("stage-empty");
const previewChip = document.getElementById("preview-chip");
const previewTitle = document.getElementById("preview-title");
const previewBadge = document.getElementById("preview-badge");

const RING_LENGTH = 2 * Math.PI * 40;
const POLL_MS = 2000;
const KNOWN_STATUSES = new Set(["AVAILABLE", "OCCUPIED", "UNKNOWN"]);
const LAYOUT_STORAGE_KEY = "parkline-lot-layout";
const MARK_STORAGE_KEY = "parkline-mark-method";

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

function selectedMarkMethod() {
  const chosen = document.querySelector('input[name="mark-method"]:checked');
  if (chosen && (chosen.value === "auto" || chosen.value === "ai")) return chosen.value;
  return "draw";
}

function setMarkMethod(method) {
  const value = method === "auto" || method === "ai" ? method : "draw";
  const radio = document.querySelector(`input[name="mark-method"][value="${value}"]`);
  if (radio) radio.checked = true;
  try {
    window.localStorage.setItem(MARK_STORAGE_KEY, value);
  } catch (error) {
    // Ignore storage failures in private browsing.
  }
  if (value === "draw") leaveExampleMode();
  return value;
}

function storedMarkMethod() {
  try {
    return window.localStorage.getItem(MARK_STORAGE_KEY);
  } catch (error) {
    return null;
  }
}

const STEP_COPY = [
  {
    title: "Draw stalls",
    help: "Four corners. The stall count starts at 1.",
    hint: "Corner 1 of 4",
    next: "Generate",
  },
  {
    title: "Adjust",
    help: "Drag a corner, or duplicate a stall onto the next row.",
    hint: "Select a space",
    next: "Monitor",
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
let currentFilter = "AVAILABLE";
let pinnedClock = "";
let selectedStall = null;
let lastStatus = null;
let pollTimer = null;
let selectedEditIndex = null;
let editAction = null;
let editStart = null;
let editOrigin = null;
let editingExisting = false;
let returnToLive = false;
let developerMode = false;
let tunedSpaces = [];
let tuneTimer = null;
let tuneSerial = 0;
let holdLive = false;
let markingExamples = false;
let exampleStalls = [];
let detectBusy = false;

function exampleModeActive() {
  return markingExamples && step === 0 && selectedLotLayout() === "angled";
}

function leaveExampleMode() {
  markingExamples = false;
  exampleStalls = [];
  pendingPoints = [];
}
let loadedInputPath = "";
let workingPhoto = null;
let showingPreview = false;
let previewRequest = 0;
let pathPreviewTimer = null;
let previewObjectUrl = "";
const MEDIA_EXT = /\.(jpe?g|png|bmp|webp|mp4|avi|mov|mkv|webm|m4v)$/i;

const HANDLE_SIZE = 18;

function fitStage(stage, width, height) {
  if (!stage || !width || !height) return;
  stage.style.aspectRatio = `${width} / ${height}`;
}

function show(view) {
  const isSetup = view === "setup";
  if (isSetup) leaveDeveloperMode();
  setupView.hidden = !isSetup;
  liveView.hidden = isSetup;
  setupView.classList.toggle("hidden", !isSetup);
  liveView.classList.toggle("hidden", isSetup);
  if (isSetup) clock.removeAttribute("title");
  tickClock();
}

function pad(value) {
  return String(value).padStart(2, "0");
}

function tickClock() {
  if (pinnedClock && liveView && !liveView.hidden) {
    clock.textContent = pinnedClock;
    return;
  }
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

function quadOf(space) {
  if (Array.isArray(space.quad) && space.quad.length === 4) {
    return uncrossQuad(space.quad.map((point) => [Number(point[0]), Number(point[1])]));
  }
  return rectToQuad(rectOf(space));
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

function stallCountAt(index) {
  const value = Number(rowCounts[index]);
  return Number.isInteger(value) && value > 0 ? value : 1;
}

function drawnName(index) {
  return stallCountAt(index) === 1 ? `Stall ${index + 1}` : `Row ${index + 1}`;
}

function drawnMark(index) {
  return stallCountAt(index) === 1 ? `STALL ${index + 1}` : `ROW ${index + 1}`;
}

function renderRowCountFields() {
  const showCounts = step === 0 && rows.length > 0 && !isUncommittedPreview();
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
    const name = document.createElement("span");
    name.className = "row-count-name";
    name.textContent = drawnName(index);
    const input = document.createElement("input");
    input.id = `row-count-${index}`;
    input.type = "number";
    input.min = "1";
    input.step = "1";
    input.value = rowCounts[index] || "1";
    input.addEventListener("input", () => {
      rowCounts[index] = input.value;
      name.textContent = drawnName(index);
      redrawSetup();
    });
    label.append(name, input);
    rowCountFields.appendChild(label);
  });
}

function isUncommittedPreview() {
  const path = inputPath.value.trim();
  return Boolean(showingPreview && path && path !== loadedInputPath);
}

function updatePreviewChrome() {
  const path = inputPath.value.trim();
  const uncommitted = isUncommittedPreview();
  if (previewTitle) previewTitle.textContent = path ? fileName(path) : "No file selected";
  if (previewBadge) {
    previewBadge.hidden = !lotPhoto;
    previewBadge.textContent = uncommitted ? "Preview" : "Ready";
    previewBadge.className = uncommitted ? "pill waiting" : "pill snapshot";
  }
  if (previewChip) previewChip.hidden = !lotPhoto;
  if (stageEmpty) stageEmpty.hidden = Boolean(lotPhoto);
  canvas.hidden = !lotPhoto;
  canvas.style.pointerEvents = lotPhoto && !uncommitted && !detectBusy ? "auto" : "none";
  if (useInputBtn) useInputBtn.textContent = uncommitted ? "Use file" : "Use lot";
}

function updateEditorChrome() {
  const previewOnly = isUncommittedPreview();
  const editing = step === 1 && !previewOnly;
  const hasSelection = editing && selectedEditIndex != null;
  deleteBtn.hidden = !hasSelection;
  duplicateBtn.hidden = !hasSelection;
  thresholdField.hidden = !hasSelection;
  undoBtn.hidden = previewOnly || step !== 0;
  undoBtn.disabled = previewOnly;
  undoBtn.textContent = "Undo";
  const markMethod = selectedMarkMethod();
  autoBtn.hidden = step !== 0 || markMethod !== "auto";
  autoBtn.disabled = previewOnly || detectBusy;
  aiBtn.hidden = step !== 0 || markMethod !== "ai";
  aiBtn.disabled = previewOnly || detectBusy;
  aiBtn.textContent = exampleModeActive() && exampleStalls.length >= 2 ? "Label" : "AI";
  backBtn.textContent = exampleModeActive() ? "Draw" : returnToLive && step === 0 ? "Live" : "Back";
  backBtn.disabled = step === 0 && !editingExisting && !exampleModeActive() && !returnToLive;
  if (!detectBusy) nextBtn.disabled = previewOnly;

  if (previewOnly) {
    drawHint.textContent = "Preview. Use this file to mark stalls.";
  } else if (hasSelection) {
    const space = previewSpaces[selectedEditIndex];
    spaceThreshold.value = space.threshold == null ? "" : String(space.threshold);
    drawHint.textContent = `Space ${space.id}. Drag a corner.`;
  } else if (editing) {
    drawHint.textContent = `Drag corners · ${previewSpaces.length}`;
  } else if (exampleModeActive() && exampleStalls.length >= 2) {
    drawHint.textContent = "Ready for AI";
  } else if (exampleModeActive() && pendingPoints.length) {
    drawHint.textContent = `Stall ${exampleStalls.length + 1} · corner ${pendingPoints.length + 1}`;
  } else if (exampleModeActive()) {
    drawHint.textContent = `Stall ${exampleStalls.length + 1} · corner 1`;
  } else if (pendingPoints.length) {
    drawHint.textContent = `Corner ${pendingPoints.length + 1} of 4`;
  } else if (!lotPhoto) {
    drawHint.textContent = "Select a file";
  } else if (step === 0) {
    drawHint.textContent = copyForStep(0).hint;
  }

  renderRowCountFields();
  updatePreviewChrome();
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
  if (!lotPhoto) {
    updateEditorChrome();
    return;
  }

  canvas.width = lotPhoto.naturalWidth;
  canvas.height = lotPhoto.naturalHeight;
  fitStage(setupStage, canvas.width, canvas.height);
  context.drawImage(lotPhoto, 0, 0);

  if (isUncommittedPreview()) {
    updateEditorChrome();
    return;
  }

  if (step === 0) {
    rows.forEach((row, index) => {
      const quad = uncrossQuad(row.quad || rectToQuad(row));
      drawQuad(quad, "rgb(110, 176, 255)", drawnMark(index));
    });
    exampleStalls.forEach((quad, index) => {
      drawQuad(uncrossQuad(quad), "rgb(255, 170, 40)", `STALL ${index + 1}`);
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

function copyForStep(nextStep) {
  if (exampleModeActive()) {
    return {
      title: "Two examples",
      help: "Mark two neighboring stalls. AI copies that shape.",
      hint: "Stall 1 · corner 1",
      next: STEP_COPY[0].next,
    };
  }
  if (nextStep === 0 && selectedMarkMethod() === "draw") {
    return {
      title: "Draw stalls",
      help: "Four corners. The stall count starts at 1.",
      hint: "Corner 1 of 4",
      next: "Generate",
    };
  }
  if (nextStep === 0 && selectedMarkMethod() === "auto") {
    return {
      title: "Auto",
      help: "Search this frame for painted stalls.",
      hint: "Auto, or corner 1 of 4",
      next: "Generate",
    };
  }
  if (nextStep === 0 && selectedMarkMethod() === "ai") {
    return {
      title: "AI",
      help:
        selectedLotLayout() === "angled"
          ? "Mark two neighboring stalls, then AI."
          : "Send this frame to Groq.",
      hint: "AI, or corner 1 of 4",
      next: "Generate",
    };
  }
  return STEP_COPY[nextStep];
}

function setStep(nextStep) {
  step = nextStep;
  const copy = copyForStep(step);
  setupTitle.textContent = copy.title;
  setupHelp.textContent = copy.help;
  drawHint.textContent = copy.hint;
  nextBtn.textContent = copy.next;
  setupSteps.forEach((item, index) => {
    item.classList.toggle("is-active", index === step);
  });
  backBtn.disabled = step === 0 && !editingExisting && !exampleModeActive() && !returnToLive;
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
  if (detectBusy || !lotPhoto || isUncommittedPreview()) return;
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

function storeExampleStall(quad) {
  if (exampleStalls.length >= 2) return;
  exampleStalls.push(quad.map((point) => [Math.round(point[0]), Math.round(point[1])]));
}

function quadsFromRows(limit = 2) {
  return rows
    .filter((row) => Array.isArray(row.quad) && row.quad.length === 4)
    .slice(0, limit)
    .map((row) => row.quad.map((point) => [Math.round(point[0]), Math.round(point[1])]));
}

function finishPendingQuad() {
  const quad = uncrossQuad(pendingPoints.map((point) => [point.x, point.y]));
  pendingPoints = [];
  if (step === 0 && exampleModeActive()) {
    storeExampleStall(quad);
    return;
  }
  if (step === 0) {
    rows.push({ quad });
    rowCounts.push("1");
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

  if (exampleModeActive() && exampleStalls.length >= 2) {
    pendingPoints = [];
    redrawSetup();
    return;
  }

  if (box[2] < 12 || box[3] < 12) {
    pendingPoints.push(point);
    if (pendingPoints.length === 4) finishPendingQuad();
    redrawSetup();
    return;
  }

  const clamped = clampBox(box);
  const quad = rectToQuad(clamped);
  if (step === 0 && exampleModeActive()) {
    storeExampleStall(quad);
    pendingPoints = [];
    redrawSetup();
    return;
  }
  if (step === 0) {
    rows.push({ quad });
    rowCounts.push("1");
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
    if (isUncommittedPreview()) {
      throw new Error("Use this file before marking stalls.");
    }

    if (step === 0) {
      if (!lotPhoto) throw new Error("Choose an image or video before marking rows.");
      if (exampleModeActive()) {
        if (exampleStalls.length < 2) {
          throw new Error("Mark two neighboring stalls, then click AI detect.");
        }
        await aiDetect();
        return;
      }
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
    returnToLive = false;
    selectedEditIndex = null;
    show("live");
    await refreshLive();
  } catch (error) {
    setupHelp.textContent = error.message;
  } finally {
    nextBtn.disabled = isUncommittedPreview();
  }
}

function goBack() {
  if (exampleModeActive()) {
    leaveExampleMode();
    setMarkMethod("draw");
    setStep(0);
    return;
  }
  if (step === 0 && returnToLive) {
    returnToLive = false;
    show("live");
    refreshLive();
    return;
  }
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

function setPollRate() {
  if (!pollTimer) return;
  window.clearInterval(pollTimer);
  pollTimer = window.setInterval(refreshLive, developerMode ? 700 : POLL_MS);
}

function leaveDeveloperMode() {
  const wasActive = developerMode;
  developerMode = false;
  window.clearTimeout(tuneTimer);
  if (developerPanel) developerPanel.hidden = true;
  if (liveSpaceField) liveSpaceField.hidden = true;
  if (liveSpaceScore) liveSpaceScore.textContent = "";
  if (editLiveBtn) {
    editLiveBtn.classList.remove("is-active");
    editLiveBtn.setAttribute("aria-pressed", "false");
  }
  if (wasActive) setPollRate();
}

function savedSpace(spaceId) {
  return (tunedSpaces || []).find((space) => Number(space.id) === Number(spaceId)) || null;
}

function syncSelectedSpaceField() {
  const selected = developerMode && selectedStall != null;
  if (liveSpaceField) liveSpaceField.hidden = !selected;
  if (!selected) {
    if (liveSpaceScore) liveSpaceScore.textContent = "";
    return;
  }
  if (liveSpaceId) liveSpaceId.textContent = pad(selectedStall);
  const saved = savedSpace(selectedStall);
  const live = (lastStatus?.spaces || []).find((space) => Number(space.id) === Number(selectedStall));
  if (liveSpaceThreshold && document.activeElement !== liveSpaceThreshold) {
    liveSpaceThreshold.value = saved && saved.threshold != null ? String(saved.threshold) : "";
  }
  if (!liveSpaceScore) return;
  const score = Number(live?.edge_ratio);
  liveSpaceScore.textContent = Number.isFinite(score)
    ? `Edge score ${score.toFixed(3)}. Raise the threshold to mark this stall open.`
    : "Empty uses the edge threshold.";
}

function readTuneBody() {
  const thresholdText = liveThresholdInput.value.trim();
  const framesText = liveStableInput.value.trim();
  if (!thresholdText || thresholdText.endsWith(".") || !framesText || framesText.endsWith(".")) {
    return null;
  }
  const threshold = Number(thresholdText);
  const frames = Number(framesText);
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) return null;
  if (!Number.isInteger(frames) || frames < 1) return null;
  const body = { edge_threshold: threshold, stable_frames: frames };
  if (selectedStall != null && liveSpaceField && !liveSpaceField.hidden) {
    const raw = liveSpaceThreshold.value.trim();
    if (raw.endsWith(".")) return null;
    body.space_id = selectedStall;
    if (raw === "") {
      body.space_threshold = null;
    } else {
      const value = Number(raw);
      if (!Number.isFinite(value) || value < 0 || value > 1) return null;
      body.space_threshold = value;
    }
  }
  return body;
}

async function pushTune() {
  const body = readTuneBody();
  if (!body || !developerMode) return;
  const serial = ++tuneSerial;
  holdLive = true;
  try {
    const payload = await fetchJSON("/api/tune", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (serial !== tuneSerial || !developerMode) return;
    if (payload.edge_threshold != null) edgeThresholdInput.value = payload.edge_threshold;
    if (payload.stable_frames != null) stableFramesInput.value = payload.stable_frames;
    if (Array.isArray(payload.spaces)) tunedSpaces = payload.spaces;
    if (payload.status) renderLive(payload.status, payload);
    else syncSelectedSpaceField();
  } catch (error) {
    if (serial === tuneSerial) setSuggestion(error.message, "error");
  } finally {
    if (serial === tuneSerial) holdLive = false;
  }
}

function scheduleTune() {
  if (!developerMode) return;
  window.clearTimeout(tuneTimer);
  tuneTimer = window.setTimeout(pushTune, 180);
}

async function toggleDeveloperMode() {
  if (developerMode) {
    leaveDeveloperMode();
    return;
  }
  try {
    const payload = await fetchJSON("/api/spaces");
    if (!payload.spaces || !payload.spaces.length) {
      throw new Error("No saved stalls to tune yet.");
    }
    tunedSpaces = payload.spaces;
    developerMode = true;
    if (payload.default_threshold != null) {
      liveThresholdInput.value = payload.default_threshold;
      edgeThresholdInput.value = payload.default_threshold;
    } else {
      liveThresholdInput.value = edgeThresholdInput.value;
    }
    liveStableInput.value = stableFramesInput.value;
    developerPanel.hidden = false;
    editLiveBtn.classList.add("is-active");
    editLiveBtn.setAttribute("aria-pressed", "true");
    setPollRate();
    syncSelectedSpaceField();
  } catch (error) {
    developerMode = false;
    setSuggestion(error.message, "error");
  }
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
    setupHelp.textContent = `${payload.count} spaces. Drag, duplicate, then Monitor.`;
  } catch (error) {
    setSuggestion(error.message, "error");
  }
}

function undoRow() {
  if (pendingPoints.length) {
    pendingPoints.pop();
    redrawSetup();
    return;
  }
  if (exampleModeActive() && exampleStalls.length) {
    exampleStalls.pop();
    redrawSetup();
    return;
  }
  rows.pop();
  rowCounts.pop();
  previewSpaces = [];
  redrawSetup();
}

function setDetectBusy(busy) {
  detectBusy = busy;
  autoBtn.disabled = busy;
  autoLiveBtn.disabled = busy;
  aiBtn.disabled = busy;
  aiLiveBtn.disabled = busy;
  if (!busy) updatePreviewChrome();
}

async function autoDetect() {
  return detectStalls("auto");
}

async function aiDetect() {
  return detectStalls("ai");
}

async function detectStalls(kind) {
  const fromLive = liveView.hidden === false;
  if (!fromLive && isUncommittedPreview()) {
    setupHelp.textContent = "Use this file before detecting stalls.";
    return;
  }
  const usingAi = kind === "ai";
  const layout = selectedLotLayout();
  if (usingAi && layout === "angled" && exampleStalls.length < 2) {
    const drawn = quadsFromRows(2);
    if (drawn.length === 2) {
      exampleStalls = drawn;
    } else {
      markingExamples = true;
      pendingPoints = [];
      show("setup");
      setStep(0);
      const rail = document.querySelector(".setup-rail");
      if (rail) rail.scrollTop = 0;
      return;
    }
  }
  const seeded = usingAi && layout === "angled" && exampleStalls.length === 2;
  if (!usingAi) leaveExampleMode();
  const savedExamples = exampleStalls.map((quad) => quad.map((point) => point.slice()));
  try {
    setDetectBusy(true);
    markingExamples = false;
    show("setup");
    setStep(0);
    if (seeded) {
      setupTitle.textContent = "Label";
      setupHelp.textContent = "Copying your two stalls…";
    } else {
      setupHelp.textContent = usingAi ? "Detecting stalls…" : "Scanning for stalls…";
    }

    const payload = await fetchJSON(usingAi ? "/api/ai-detect" : "/api/autodetect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(
        usingAi
          ? {
              api_key: groqKeyInput.value.trim(),
              layout,
              ...(seeded ? { examples: savedExamples } : {}),
            }
          : { layout }
      ),
    });

    previewSpaces = payload.spaces;
    rows = [];
    rowCounts = [];
    pendingPoints = [];
    exampleStalls = [];
    markingExamples = false;
    selectedEditIndex = null;
    editingExisting = fromLive;
    show("setup");
    setStep(1);
    setupHelp.textContent = payload.remembered
      ? `${payload.count} saved stalls for this file. Edit them, then Monitor.`
      : `${payload.count} stalls. Remove extras, then Monitor.`;
    if (usingAi) markSavedApiKey(payload.has_ai_key);
  } catch (error) {
    show("setup");
    if (seeded) {
      exampleStalls = savedExamples;
      markingExamples = true;
    }
    setStep(0);
    setupHelp.textContent = error.message;
    if (!seeded) drawHint.textContent = "Draw the rows instead";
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
  const named = state?.input_path ? fileName(state.input_path) : label;
  sourcePill.textContent = named;
  sourcePill.title = label;
  sourceLine.textContent = label;
  inputKind.textContent = "";
}

function formatObserved(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
  });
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
  if (developerMode) syncSelectedSpaceField();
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

    group.append(title, polygon);
    if (statusName !== "OCCUPIED" || selected || suggestedSpace) group.append(text);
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
    const emptyLabel = {
      all: "No spaces",
      AVAILABLE: "None open",
      OCCUPIED: "None taken",
      UNKNOWN: "None unknown",
    };
    empty.textContent = emptyLabel[currentFilter] || "None";
    stallBoard.appendChild(empty);
    return;
  }

  spaces.forEach((space) => {
    const item = document.createElement("li");
    const suggestedSpace = suggested && Number(suggested.id) === Number(space.id);
    const selected = selectedStall === Number(space.id);
    item.classList.add(space.status.toLowerCase());
    if (suggestedSpace) item.classList.add("is-suggested");
    if (selected) item.classList.add("is-selected");
    item.textContent = pad(space.id);
    item.title = suggestedSpace ? "Next" : prettyStatus(space.status);
    item.setAttribute(
      "aria-label",
      `Space ${pad(space.id)}, ${suggestedSpace ? "next" : prettyStatus(space.status).toLowerCase()}`
    );

    item.addEventListener("click", () => selectStall(space.id, lastStatus));
    stallBoard.appendChild(item);
    if (selected && scrollSelected) item.scrollIntoView({ block: "nearest" });
  });
}

function lotHeading(state) {
  const processing = state?.processing_state;
  if (processing === "snapshot") return "Snapshot";
  if (processing === "completed") return "Final";
  if (processing === "stopped") return "Stopped";
  if (processing === "error") return "Unavailable";
  if (processing === "running" && state.replay) return "Replay";
  if (processing === "running") return "Live";
  return "Parking lot";
}

function setSuggestion(text, kind) {
  suggestion.textContent = text || "";
  suggestion.classList.toggle("is-action", kind === "action");
  suggestion.classList.toggle("is-error", kind === "error");
}

function suggestionFor(status, state) {
  const processing = state?.processing_state;
  if (processing === "error") {
    return state.error || status?.error || "Processing failed.";
  }

  const spaces = status?.spaces || [];
  const openStall = firstAvailable(spaces);
  if (openStall) return `Park ${pad(openStall.id)}`;
  if (processing === "running" && status && status.total > 0 && status.unknown === status.total) {
    return "Settling";
  }
  if (status && status.available === 0 && status.total > 0) return "Full";
  return "";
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
  if (unknownStat) unknownStat.hidden = Number(unknown) === 0;
  ringFill.style.strokeDasharray = String(RING_LENGTH);
  ringFill.style.strokeDashoffset = String(RING_LENGTH * (1 - ratio));
  if (Number.isFinite(total) && total > 0 && Number.isFinite(availableNumber)) {
    openPercent.textContent = `${Math.round(ratio * 100)}%`;
    capacityLine.textContent = String(total);
  } else {
    openPercent.textContent = "—";
    capacityLine.textContent = "—";
  }
  pinnedClock = formatObserved(status?.observed_at);
  updatedAt.textContent = pinnedClock;
  if (pinnedClock) {
    clock.textContent = pinnedClock;
    clock.title = "Observed";
  } else {
    clock.removeAttribute("title");
  }
  lotTitle.textContent = lotHeading(state);
  applySourceLabel(state);
  const suggestionText = suggestionFor(status, state);
  const suggestionKind = suggestionText.startsWith("Park ")
    ? "action"
    : state?.processing_state === "error"
      ? "error"
      : "";
  setSuggestion(suggestionText, suggestionKind);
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
  if (developerMode) syncSelectedSpaceField();
}

async function refreshLive() {
  if (holdLive) return;
  const serial = tuneSerial;
  try {
    const state = await fetchJSON("/api/state");
    if (holdLive || serial !== tuneSerial) return;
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
    if (holdLive || serial !== tuneSerial) return;
    renderLive(status, state);
  } catch (error) {
    setLiveStatus("offline", "Offline");
    setSuggestion(`Connection failed. ${error.message}`, "error");
  }
}

function drawRowsFromLive() {
  setMarkMethod("draw");
  pendingPoints = [];
  returnToLive = true;
  show("setup");
  setStep(0);
}

function clearDraftStalls() {
  rows = [];
  rowCounts = [];
  pendingPoints = [];
  previewSpaces = [];
  selectedEditIndex = null;
  editingExisting = false;
  drawing = null;
  drawStart = null;
  lastStatus = null;
}

async function resetLot() {
  const confirmed = window.confirm(
    "This action will clear all stalls. Are you sure?"
  );
  if (!confirmed) return;

  await fetchJSON("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: "{}",
  });

  clearDraftStalls();
  returnToLive = false;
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
    const previousPath = loadedInputPath;
    applyStateToForm(state);
    applySourceLabel(state);
    if (state.error) {
      inputError.textContent = state.error;
      setLiveStatus("error", "Error");
      show("setup");
      return;
    }
    if (state.input_path) loadedInputPath = state.input_path;
    const inputChanged = Boolean(previousPath) && state.input_path !== previousPath;
    previewRequest += 1;
    if (inputChanged) {
      clearDraftStalls();
      leaveExampleMode();
    }
    if (state.has_frame) {
      lotPhoto = await loadLotPhoto();
      workingPhoto = lotPhoto;
      showingPreview = false;
      redrawSetup();
    }
    markSelectedFile(inputPath.value.trim());
    if (!inputChanged && state.has_spaces && state.processing_state !== "idle") {
      show("live");
      await refreshLive();
      return;
    }
    show("setup");
    setStep(0);
    setupHelp.textContent = inputChanged
      ? state.has_remembered_stalls
        ? "This file has saved stalls. Auto reloads them."
        : "New lot loaded. Mark this lot, or use auto-detect."
      : "File ready. Click the four corners of each stall. The count starts at 1.";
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

function markSelectedFile(path, scroll) {
  const selected = String(path || "").trim();
  inputList.querySelectorAll(".file-option").forEach((button) => {
    const match = button.dataset.path === selected;
    button.classList.toggle("is-selected", match);
    button.setAttribute("aria-selected", match ? "true" : "false");
    if (match && scroll) button.scrollIntoView({ block: "nearest" });
  });
}

function selectListedFile(path) {
  inputPath.value = path;
  inputError.textContent = "";
  markSelectedFile(path, true);
  showFilePreview(path);
}

async function loadPreviewImage(path) {
  const response = await fetch(`/api/frame-preview?path=${encodeURIComponent(path)}`);
  if (!response.ok) {
    let message = "Could not preview that file.";
    try {
      const payload = await response.json();
      if (payload.error) message = payload.error;
    } catch (error) {
      // Keep the generic message when the body is not JSON.
    }
    throw new Error(message);
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  try {
    const image = await new Promise((resolve, reject) => {
      const picture = new Image();
      picture.onload = () => resolve(picture);
      picture.onerror = () => reject(new Error("Could not preview that file."));
      picture.src = url;
    });
    if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = url;
    return image;
  } catch (error) {
    URL.revokeObjectURL(url);
    throw error;
  }
}

async function showFilePreview(path) {
  const requested = ++previewRequest;
  const trimmed = String(path || "").trim();
  if (!trimmed) {
    showingPreview = false;
    updatePreviewChrome();
    return;
  }
  if (trimmed === loadedInputPath && workingPhoto) {
    showingPreview = false;
    lotPhoto = workingPhoto;
    inputError.textContent = "";
    redrawSetup();
    return;
  }
  drawHint.textContent = `Loading ${fileName(trimmed)}…`;
  try {
    const image = await loadPreviewImage(trimmed);
    if (requested !== previewRequest) return;
    if (inputPath.value.trim() !== trimmed) return;
    lotPhoto = image;
    showingPreview = trimmed !== loadedInputPath;
    if (!showingPreview) workingPhoto = image;
    inputError.textContent = "";
    redrawSetup();
  } catch (error) {
    if (requested !== previewRequest) return;
    inputError.textContent = error.message;
    updatePreviewChrome();
  }
}

function fillInputList(inputs) {
  inputList.replaceChildren();
  const files = inputs || [];
  if (!files.length) {
    const empty = document.createElement("p");
    empty.className = "file-empty";
    empty.textContent = "Add a file to data/.";
    inputList.appendChild(empty);
    return;
  }
  files.forEach((item) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "file-option";
    button.dataset.path = item.path;
    button.title = item.name;
    button.setAttribute("role", "option");
    const name = document.createElement("span");
    name.className = "file-name";
    name.textContent = item.name;
    const kind = document.createElement("span");
    kind.className = `file-kind is-${item.source_type}`;
    kind.textContent = item.source_type === "video" ? "Video" : "Image";
    button.append(name, kind);
    button.addEventListener("click", () => selectListedFile(item.path));
    inputList.appendChild(button);
  });
  markSelectedFile(inputPath.value.trim());
}

function showInputSetup() {
  returnToLive = true;
  show("setup");
  setStep(0);
  markSelectedFile(inputPath.value.trim(), true);
  setupHelp.textContent = "A new file clears saved stalls.";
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
    setSuggestion(`Connection failed. ${error.message}`, "error");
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

inputPath.addEventListener("input", () => {
  markSelectedFile(inputPath.value.trim());
  window.clearTimeout(pathPreviewTimer);
  const value = inputPath.value.trim();
  if (!MEDIA_EXT.test(value)) return;
  pathPreviewTimer = window.setTimeout(() => showFilePreview(value), 350);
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
drawLiveBtn.addEventListener("click", drawRowsFromLive);
editLiveBtn.addEventListener("click", toggleDeveloperMode);
boxesBtn.addEventListener("click", () => {
  leaveDeveloperMode();
  editCurrentStalls();
});
liveThresholdInput.addEventListener("input", scheduleTune);
liveStableInput.addEventListener("input", scheduleTune);
liveSpaceThreshold.addEventListener("input", scheduleTune);
resetBtn.addEventListener("click", resetLot);
stopBtn.addEventListener("click", stopVideo);
changeInputBtn.addEventListener("click", showInputSetup);
inputForm.addEventListener("submit", useSelectedInput);
document.querySelectorAll('input[name="lot-layout"]').forEach((input) => {
  input.addEventListener("change", () => {
    const layout = setLotLayout(input.value);
    if (layout !== "angled") leaveExampleMode();
    if (liveView.hidden) setStep(step);
  });
});
document.querySelectorAll('input[name="mark-method"]').forEach((input) => {
  input.addEventListener("change", () => {
    setMarkMethod(input.value);
    if (liveView.hidden) setStep(step);
  });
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
  const remembered = storedMarkMethod();
  if (remembered) setMarkMethod(remembered);
  show("setup");
  setStep(0);

  try {
    const state = await fetchJSON("/api/state");
    applyStateToForm(state);
    applySourceLabel(state);
    if (!state.error && state.input_path) loadedInputPath = state.input_path;
    const inputs = await fetchJSON("/api/inputs");
    fillInputList(inputs.inputs);

    if (state.has_frame) {
      try {
        lotPhoto = await loadLotPhoto();
        workingPhoto = lotPhoto;
        showingPreview = false;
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
    setPollRate();
  } catch (error) {
    setupHelp.textContent = error.message;
    setLiveStatus("offline", "Offline");
    setSuggestion(`Connection failed. ${error.message}`, "error");
  }
}

start();
