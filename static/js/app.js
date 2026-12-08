const $ = (id) => document.getElementById(id);

let selectedFile = null;
let previewObjectUrl = null;
let cameraStream = null;
let selectedMood = "calm";

const EMOJI = {
  happy: "😊",
  sad: "😢",
  angry: "😠",
  fear: "😨",
  surprise: "😲",
  disgust: "🤢",
  neutral: "😐",
  sleepy: "😴",
  confused: "😕",
  calm: "😌",
};

const ENERGY_LABELS = {
  1: "1 / 5 · Very low",
  2: "2 / 5 · Low",
  3: "3 / 5 · Balanced",
  4: "4 / 5 · Good",
  5: "5 / 5 · Energized",
};

const STORAGE_KEY = "mindcare_local_checkins_v1";

/* ---------------- Meditation videos (loaded only on click) ---------------- */
function stopMeditationVideos() {
  document.querySelectorAll(".med-video iframe").forEach((frame) => {
    frame.previousElementSibling.classList.remove("hidden");
    frame.remove();
  });
}

document.querySelectorAll(".med-play").forEach((btn) => {
  btn.addEventListener("click", () => {
    stopMeditationVideos();
    const frame = document.createElement("iframe");
    frame.src = `https://www.youtube-nocookie.com/embed/${btn.dataset.video}?autoplay=1&rel=0`;
    frame.title = btn.dataset.title;
    frame.allow = "autoplay; encrypted-media; fullscreen; picture-in-picture";
    frame.allowFullscreen = true;
    frame.referrerPolicy = "strict-origin-when-cross-origin";
    btn.classList.add("hidden");
    btn.after(frame);
    logActivity("meditation", btn.dataset.title);
  });
});

document.querySelectorAll(".med-size").forEach((btn) => {
  btn.addEventListener("click", () => {
    const card = btn.closest(".med-card");
    const big = card.classList.toggle("big");
    btn.textContent = big ? "⛶ Small" : "⛶ Big";
    btn.setAttribute("aria-pressed", String(big));
    if (big) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
});

/* ---------------- Usage record (see savedata.py) ---------------- */
function logActivity(section, video = "") {
  fetch("/api/activity", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ section, video }),
  }).catch(() => {});
}

/* ---------------- Section Navigation ---------------- */
function switchSection(sectionName) {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.section === sectionName);
  });
  document.querySelectorAll(".app-section").forEach((sec) => {
    sec.classList.toggle("hidden", sec.id !== `section-${sectionName}`);
  });
  if (sectionName !== "meditation") {
    stopMeditationVideos();
  }
  if (sectionName !== "expression") {
    stopCamera();
  }
}

document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    switchSection(btn.dataset.section);
    logActivity(btn.dataset.section);
  });
});

document.querySelector("[data-nav='expression']")?.addEventListener("click", (e) => {
  e.preventDefault();
  switchSection("expression");
});

/* ---------------- Shared UI Helpers ---------------- */
function setStatus(message, error = false) {
  const el = $("status");
  el.textContent = message;
  el.className = "status" + (error ? " error" : "");
}

function renderActivityCards(container, categories) {
  container.innerHTML = "";
  if (!categories) return;
  const order = [
    ["mindfulness", "Mindfulness"],
    ["movement", "Movement"],
    ["music", "Music & Sound"],
    ["connection", "Connection"],
  ];
  order.forEach(([key, title]) => {
    if (!categories[key]) return;
    const card = document.createElement("div");
    card.className = "activity-card";
    const small = document.createElement("small");
    small.textContent = title;
    const p = document.createElement("p");
    p.textContent = categories[key];
    card.append(small, p);
    container.appendChild(card);
  });
}

/* ---------------- Expression AI: Upload & Camera ---------------- */
function showInputTab(which) {
  const upload = which === "upload";
  $("uploadTab").classList.toggle("active", upload);
  $("cameraTab").classList.toggle("active", !upload);
  window.faceScan?.hide();
  $("preview").classList.remove("hidden");
  $("uploadArea").classList.toggle("hidden", !upload);
  $("cameraArea").classList.toggle("hidden", upload);
  setStatus("");
  if (upload) stopCamera();
}

$("uploadTab").addEventListener("click", () => showInputTab("upload"));
$("cameraTab").addEventListener("click", () => showInputTab("camera"));

function loadSelectedFile(file) {
  if (!file) return;
  selectedFile = file;
  if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
  previewObjectUrl = URL.createObjectURL(file);
  $("preview").src = previewObjectUrl;
  window.faceScan?.hide();
  $("preview").classList.remove("hidden");
  $("faceBox").classList.add("hidden");
  $("previewWrap").classList.remove("hidden");
  setStatus("Photo ready to analyze.");
}

$("imageInput").addEventListener("change", (event) => {
  loadSelectedFile(event.target.files[0] || null);
});

const dropzone = $("dropzone");
["dragenter", "dragover"].forEach((evtName) => {
  dropzone.addEventListener(evtName, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((evtName) => {
  dropzone.addEventListener(evtName, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  });
});
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) loadSelectedFile(file);
});

$("removeImage").addEventListener("click", () => {
  selectedFile = null;
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = null;
  }
  $("imageInput").value = "";
  window.faceScan?.hide();
  $("preview").classList.remove("hidden");
  $("faceBox").classList.add("hidden");
  $("previewWrap").classList.add("hidden");
  setStatus("");
});

function renderExpressionResult(data, fromUpload = true) {
  $("emptyState").classList.add("hidden");
  $("result").classList.remove("hidden");
  window.lastExpression = { expression: data.expression, confidence: data.confidence };
  $("expression").textContent = data.expression;
  $("expressionEmoji").textContent = EMOJI[data.expression] || "🙂";
  $("usedModelTag").textContent = data.model_label || data.model_used || "Analyzer";
  $("confidence").textContent = `${data.confidence}%`;
  $("confidenceBar").style.width = `${data.confidence}%`;
  $("notice").textContent = `${data.notice} ${data.disclaimer}`;

  if (fromUpload && data.face_found && data.face_box) {
    const box = $("faceBox");
    box.style.left = `${data.face_box.x}%`;
    box.style.top = `${data.face_box.y}%`;
    box.style.width = `${data.face_box.w}%`;
    box.style.height = `${data.face_box.h}%`;
    box.classList.remove("hidden");
  } else {
    $("faceBox").classList.add("hidden");
  }

  $("suggestionTitle").textContent = data.suggestion_title;
  $("suggestions").innerHTML = "";
  data.suggestions.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    $("suggestions").appendChild(li);
  });

  renderActivityCards($("activityGrid"), data.activity_categories);

  document.querySelectorAll(".chip-btn").forEach((btn) => btn.classList.remove("selected"));
  $("feedbackAck").textContent = "";
}

async function analyzeUpload() {
  if (!selectedFile) return setStatus("Choose a photo first.", true);
  const form = new FormData();
  form.append("image", selectedFile);
  form.append("model", $("modelSelect").value);
  setStatus("Analyzing expression…");
  $("analyze").disabled = true;
  let result = null;
  try {
    await $("preview").decode();
    if (window.faceScan) {
      window.faceScan.start($("preview"));
      $("preview").classList.add("hidden");
      $("faceBox").classList.add("hidden");
    }
    const response = await fetch("/predict", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediction failed.");
    result = data;
    renderExpressionResult(data, !window.faceScan);
    setStatus("Analysis complete.");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    await window.faceScan?.finish(result);
    $("analyze").disabled = false;
  }
}

$("analyze").addEventListener("click", analyzeUpload);

async function startCamera() {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user" },
      audio: false,
    });
    $("video").srcObject = cameraStream;
    $("capture").disabled = false;
    $("startCamera").textContent = "Camera active";
    setStatus("Camera ready. Click Capture & analyze whenever you are ready.");
  } catch {
    setStatus("Could not access camera. Check browser permission and use localhost or HTTPS.", true);
  }
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
  }
  cameraStream = null;
  $("capture").disabled = true;
  $("startCamera").textContent = "Start camera";
}

$("startCamera").addEventListener("click", startCamera);

$("capture").addEventListener("click", async () => {
  const video = $("video");
  if (!video.videoWidth) return setStatus("Wait for the camera feed to appear.", true);
  const canvas = $("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  setStatus("Analyzing captured frame…");
  $("capture").disabled = true;
  let result = null;
  window.faceScan?.start(canvas);
  try {
    const response = await fetch("/predict-camera", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: canvas.toDataURL("image/jpeg", 0.9),
        model: $("modelSelect").value,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Camera prediction failed.");
    result = data;
    renderExpressionResult(data, false);
    setStatus("Camera analysis complete.");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    await window.faceScan?.finish(result);
    $("capture").disabled = false;
  }
});

document.querySelectorAll(".chip-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".chip-btn").forEach((b) => b.classList.remove("selected"));
    btn.classList.add("selected");
    $("feedbackAck").textContent =
      btn.dataset.feedback === "helpful"
        ? "Thank you — glad it felt supportive."
        : "Got it — try the Mood Check-in tab anytime.";
  });
});

/* ---------------- Self-Confirmed Mood Check-in ---------------- */
document.querySelectorAll(".mood-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.querySelectorAll(".mood-pill").forEach((p) => p.classList.remove("active"));
    pill.classList.add("active");
    selectedMood = pill.dataset.mood;
  });
});

$("energyRange").addEventListener("input", (e) => {
  $("energyLabel").textContent = ENERGY_LABELS[e.target.value] || `${e.target.value} / 5`;
});

function renderLocalHistory() {
  const enabled = $("saveHistoryToggle").checked;
  const list = $("historyList");
  const box = $("historyBox");
  let entries = [];
  try {
    entries = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
  } catch {
    entries = [];
  }

  if (!enabled && entries.length === 0) {
    box.classList.add("hidden");
    return;
  }

  if (entries.length === 0) {
    box.classList.add("hidden");
    return;
  }

  box.classList.remove("hidden");
  list.innerHTML = "";
  entries.slice(0, 5).forEach((entry) => {
    const li = document.createElement("li");
    const left = document.createElement("strong");
    left.textContent = `${entry.mood} · Energy ${entry.energy}/5`;
    const right = document.createElement("span");
    right.textContent = entry.time;
    li.append(left, right);
    list.appendChild(li);
  });
}

$("saveHistoryToggle").addEventListener("change", (e) => {
  renderLocalHistory();
});

$("clearHistoryBtn").addEventListener("click", () => {
  localStorage.removeItem(STORAGE_KEY);
  $("saveHistoryToggle").checked = false;
  renderLocalHistory();
  $("checkinStatus").textContent = "Local browser check-in log cleared.";
});

$("submitCheckin").addEventListener("click", async () => {
  const energy = Number($("energyRange").value);
  const note = $("reflectionNote").value.trim();
  $("checkinStatus").textContent = "Preparing your personalized check-in…";
  $("checkinStatus").className = "status";
  $("submitCheckin").disabled = true;

  try {
    const response = await fetch("/api/checkin", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mood: selectedMood, energy, note }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Check-in failed.");

    $("checkinEmpty").classList.add("hidden");
    $("checkinResult").classList.remove("hidden");
    $("checkinTitle").textContent = data.title;
    $("checkinReflection").textContent = data.reflection;
    $("checkinEnergyTip").textContent = data.energy_tip;

    $("checkinThemes").innerHTML = "";
    (data.themes || []).forEach((theme) => {
      const li = document.createElement("li");
      li.textContent = theme;
      $("checkinThemes").appendChild(li);
    });

    renderActivityCards($("checkinActivities"), data.activities);

    if (data.crisis_detected) {
      $("crisisAlert").classList.remove("hidden");
      $("crisisText").textContent = data.crisis_message;
    } else {
      $("crisisAlert").classList.add("hidden");
    }

    if ($("saveHistoryToggle").checked) {
      const existing = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      existing.unshift({
        mood: data.mood,
        energy: data.energy,
        time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      });
      localStorage.setItem(STORAGE_KEY, JSON.stringify(existing.slice(0, 12)));
      renderLocalHistory();
    }

    $("checkinStatus").textContent = "Check-in updated.";
  } catch (err) {
    $("checkinStatus").textContent = err.message;
    $("checkinStatus").className = "status error";
  } finally {
    $("submitCheckin").disabled = false;
  }
});

$("downloadPlan").addEventListener("click", () => {
  const lines = [
    "MindCare AI - Your Wellness Plan",
    `Date: ${new Date().toLocaleString()}`,
    "",
    $("checkinTitle").textContent,
    $("checkinReflection").textContent,
    "",
    $("checkinEnergyTip").textContent,
    ...Array.from($("checkinThemes").children, (li) => `- ${li.textContent}`),
    "",
    "SUGGESTED ACTIVITIES",
    ...Array.from($("checkinActivities").children, (card) => `\n${card.innerText.trim()}`),
    "",
    ...($("crisisAlert").classList.contains("hidden")
      ? []
      : [$("crisisText").textContent, "India Tele-MANAS: 14416 | USA & Canada: 988 | findahelpline.com", ""]),
    "This is a supportive wellness guide, not a medical diagnosis or treatment.",
  ];
  const url = URL.createObjectURL(new Blob([lines.join("\r\n")],{ type: "text/plain;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "mindcare-wellness-plan.txt";
  link.click();
  URL.revokeObjectURL(url);
});

/* ---------------- Health & Models Status ---------------- */
async function loadHealthStatus() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    const avail = data.models_available || {};
    const active = data.active_default_model || "opencv";

    $("modelStatusBadge").textContent =
      active === "hsemotion"
        ? "HSEmotion Deep AI ready (10 categories)"
        : active === "opencv"
        ? "Built-in OpenCV Analyzer ready"
        : `Default: ${active.toUpperCase()} ready`;

    const grid = $("healthStatusGrid");
    grid.innerHTML = "";
    const cards = [
      ["HSEmotion Deep AI", avail.hsemotion ? "Ready (10 Categories)" : "Unavailable", avail.hsemotion],
      ["Custom CNN", avail.cnn ? "Trained & Ready" : "Not trained yet", avail.cnn],
      ["MobileNetV2", avail.mobilenetv2 ? "Trained & Ready" : "Not trained yet", avail.mobilenetv2],
    ];
    cards.forEach(([title, status, isReady]) => {
      const card = document.createElement("div");
      card.className = "health-card" + (isReady ? " ready" : "");
      const strong = document.createElement("strong");
      strong.textContent = title;
      const span = document.createElement("span");
      span.textContent = status;
      card.append(strong, span);
      grid.appendChild(card);
    });

    const evals = data.evaluations || {};
    const evalKeys = Object.keys(evals);
    if (evalKeys.length > 0) {
      $("evalContainer").classList.remove("hidden");
      const details = $("evalDetails");
      details.innerHTML = "";
      evalKeys.forEach((key) => {
        const rep = evals[key]?.classification_report || {};
        const acc = rep.accuracy !== undefined ? `${(rep.accuracy * 100).toFixed(1)}%` : "N/A";
        const macroF1 =
          rep["macro avg"]?.["f1-score"] !== undefined
            ? `${(rep["macro avg"]["f1-score"] * 100).toFixed(1)}%`
            : "N/A";
        const p = document.createElement("p");
        p.textContent = `${key.toUpperCase()} — Validation Accuracy: ${acc} · Macro F1: ${macroF1}`;
        details.appendChild(p);
      });
    }
  } catch {
    $("modelStatusBadge").textContent = "Server status unavailable";
  }
}

/* ---------------- Support Modal ---------------- */
function openSupportModal() {
  $("supportModal").classList.remove("hidden");
}
function closeSupportModal() {
  $("supportModal").classList.add("hidden");
}

$("openSupport").addEventListener("click", openSupportModal);
$("crisisOpenModal")?.addEventListener("click", openSupportModal);
$("closeSupport").addEventListener("click", closeSupportModal);
$("supportModal").addEventListener("click", (e) => {
  if (e.target === $("supportModal")) closeSupportModal();
});
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("supportModal").classList.contains("hidden")) {
    closeSupportModal();
  }
});

window.addEventListener("beforeunload", stopCamera);
loadHealthStatus();
renderLocalHistory();
