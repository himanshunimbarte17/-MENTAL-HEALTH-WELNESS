import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// [closed shape?, MediaPipe landmark indices]
const SHAPES = [
  [false, [70, 105, 107]], [false, [336, 334, 300]],
  [true, [33, 159, 133, 145]], [true, [362, 386, 263, 374]],
  [false, [168, 4, 2]], [false, [129, 2, 358]],
  [true, [61, 39, 0, 269, 291, 405, 17, 181]], [false, [61, 13, 291]],
  [false, [127, 132, 172, 150]], [false, [356, 361, 397, 379]],
];

const $ = (id) => document.getElementById(id);
let landmarkerPromise = null;
let current = 0;
let detection = Promise.resolve();

function getLandmarker() {
  landmarkerPromise ||= FilesetResolver.forVisionTasks(CDN)
    .then((files) => FaceLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: MODEL },
      runningMode: "IMAGE",
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    }))
    .catch((error) => { landmarkerPromise = null; throw error; });
  return landmarkerPromise;
}

function setText(id, text) {
  $(id).textContent = text;
  $(id).classList.toggle("hidden", !text);
}

function drawMesh(ctx, points, width, height) {
  const at = (i) => [points[i].x * width, points[i].y * height];
  const size = Math.max(width, height);
  const xs = points.map((p) => p.x * width);
  const ys = points.map((p) => p.y * height);
  ctx.strokeStyle = ctx.fillStyle = "#ffffff";
  ctx.shadowColor = "rgba(0, 0, 0, 0.6)";
  ctx.shadowBlur = 4;
  ctx.lineWidth = size / 400;
  ctx.strokeRect(Math.min(...xs), Math.min(...ys), Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  const dots = new Set([468, 473]);
  SHAPES.forEach(([closed, indices]) => {
    ctx.beginPath();
    indices.forEach((i, n) => { ctx[n ? "lineTo" : "moveTo"](...at(i)); dots.add(i); });
    if (closed) ctx.closePath();
    ctx.stroke();
  });
  dots.forEach((i) => {
    if (!points[i]) return;
    ctx.beginPath();
    ctx.arc(...at(i), size / 190, 0, Math.PI * 2);
    ctx.fill();
  });
}

function poseText(matrix) {
  const deg = (r) => Math.round((r * 180) / Math.PI);
  const m = matrix.data;
  const tilt = deg(Math.atan2(m[6], m[10]));
  const yaw = deg(Math.asin(Math.max(-1, Math.min(1, -m[2]))));
  const roll = deg(Math.atan2(m[1], m[0]));
  return `Pose estimation:\nTilt: ${tilt}°, Roll: ${roll}°, Yaw: ${yaw}°`;
}

function gazeText(categories) {
  const score = Object.fromEntries(categories.map((c) => [c.categoryName, c.score]));
  const average = (a, b) => (score[a] + score[b]) / 2;
  const options = [
    ["Person's left", average("eyeLookOutLeft", "eyeLookInRight")],
    ["Person's right", average("eyeLookOutRight", "eyeLookInLeft")],
    ["Up", average("eyeLookUpLeft", "eyeLookUpRight")],
    ["Down", average("eyeLookDownLeft", "eyeLookDownRight")],
  ].sort((a, b) => b[1] - a[1]);
  return `Gaze direction:\n${options[0][1] > 0.35 ? options[0][0] : "Forward"}`;
}

window.faceScan = {
  // source: the captured canvas or the preview image
  start(source) {
    const run = ++current;
    const width = source.naturalWidth || source.width;
    const height = source.naturalHeight || source.height;
    const canvas = $("scanCanvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(source, 0, 0, width, height);
    ["scanEmotions", "scanGaze", "scanPose"].forEach((id) => setText(id, ""));
    setText("scanGeometry", "Scanning face…");
    $("scanWrap").classList.remove("hidden");
    $("scanStage").classList.add("scanning");

    const pause = new Promise((resolve) => setTimeout(resolve, 1500));
    detection = Promise.all([getLandmarker(), pause])
      .then(([landmarker]) => {
        if (run !== current) return;
        const found = landmarker.detect(canvas);
        const points = found.faceLandmarks[0];
        if (!points) return setText("scanGeometry", "No face landmarks found");
        drawMesh(ctx, points, width, height);
        setText("scanGaze", gazeText(found.faceBlendshapes[0].categories));
        setText("scanPose", poseText(found.facialTransformationMatrixes[0]));
        setText("scanGeometry", "Facial geometry analysis:\nKey landmarks connected");
      })
      .catch((error) => {
        console.error(error);
        if (run === current) setText("scanGeometry", "Landmarks unavailable\n(check internet)");
      });
  },

  async finish(data) {
    const run = current;
    await detection;
    if (run !== current) return;
    $("scanStage").classList.remove("scanning");
    if (!data) return;
    const top = Object.entries(data.scores).sort((a, b) => b[1] - a[1]).slice(0, 4);
    setText("scanEmotions", `Emotions detected:\n${top.map(([name, value]) => `${name[0].toUpperCase()}${name.slice(1)} (${value}%)`).join("\n")}`);
  },

  hide() {
    current++;
    $("scanWrap").classList.add("hidden");
  },
};
