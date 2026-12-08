import base64
import io
import json
import os
import re
import threading
import uuid
from datetime import datetime

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from google import genai
from google.genai import types
from PIL import Image

from auth import init_auth
from savedata import init_savedata

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except ImportError:
    ort = None
    ORT_AVAILABLE = False

try:
    from tensorflow.keras.models import load_model as tf_load_model
    TF_AVAILABLE = True
except ImportError:
    tf_load_model = None
    TF_AVAILABLE = False

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
init_auth(app)
init_savedata(app)

UPLOAD_FOLDER = os.path.join(app.root_path, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

CLASSES = [
    "happy",
    "sad",
    "angry",
    "fear",
    "surprise",
    "disgust",
    "neutral",
    "sleepy",
    "confused",
    "calm",
]

FER7_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
HSEMOTION_LABELS = ["angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

MODEL_PATHS = {
    "hsemotion": os.getenv("MINDCARE_ONNX_PATH", "models/enet_b0_8_best_vgaf.onnx"),
    "cnn": os.getenv("MINDCARE_CNN_PATH") or os.getenv("MOODMATE_CNN_PATH", "models/emotion_cnn.keras"),
    "mobilenetv2": os.getenv("MINDCARE_MOBILE_PATH") or os.getenv("MOODMATE_MOBILE_PATH", "models/emotion_mobilenetv2.keras"),
}

EVAL_PATHS = {
    "cnn": "models/cnn_evaluation.json",
    "mobilenetv2": "models/mobilenetv2_evaluation.json",
}

IMAGE_SIZES = {"cnn": 48, "mobilenetv2": 96}

MODEL_LABELS = {
    "hsemotion": "HSEmotion Deep Facial AI",
    "opencv": "Built-in OpenCV Feature Analyzer",
    "cnn": "Custom CNN (48×48)",
    "mobilenetv2": "MobileNetV2 Transfer Model (96×96)",
}

_models = {}
_onnx_sessions = {}
_cascades = {}
_lock = threading.Lock()

# Practical, uplifting wellness suggestions geared toward helping the user feel happy and steady.
SUGGESTIONS = {
    "happy": (
        "Suggestions to stay happy & share the joy",
        [
            "Take a few seconds to savor what is going right today and let yourself fully enjoy it.",
            "Share a smile, kind text, or gratitude message with someone you care about—happiness multiplies when shared.",
            "Save a quick memory, photo, or song from today so you can revisit this uplifting mood anytime.",
        ],
        {
            "mindfulness": "Take two slow breaths and notice one thing you feel genuinely grateful for right now.",
            "movement": "Keep the positive energy flowing with a brisk walk or upbeat stretch.",
            "music": "Play your favorite feel-good song and enjoy the rhythm.",
            "connection": "Send an encouraging note to a friend or family member today.",
        },
    ),
    "sad": (
        "Gentle suggestions to help you feel happy again",
        [
            "Be gentle with yourself first—step toward one small comfort like warm tea, fresh air, or natural sunlight.",
            "Listen to a comforting or uplifting playlist and take a 5-minute walk to naturally boost mood-lifting endorphins.",
            "Reach out to someone who brings warmth to your day, or watch a lighthearted clip that makes you smile.",
        ],
        {
            "mindfulness": "Name three small good things from this week, no matter how tiny they seem.",
            "movement": "Step near sunlight or take a gentle 5-minute walk to refresh your mind.",
            "music": "Play a warm, uplifting song that gently raises your spirits.",
            "connection": "Message a trusted friend or loved one—even a short check-in can brighten your day.",
        },
    ),
    "angry": (
        "Suggestions to release tension & feel happy",
        [
            "Give yourself 60 seconds away from what frustrated you so your mind can cool down and reset.",
            "Release built-up tension with slow exhales, a brisk walk, or shaking out your shoulders.",
            "Pivot intentionally to one enjoyable activity—a favorite snack, funny video, or upbeat music—to reclaim your mood.",
        ],
        {
            "mindfulness": "Try 4 slow breaths with longer exhales to replace tension with ease.",
            "movement": "Take a brisk 3-minute walk or stretch your shoulders to burn off stress.",
            "music": "Switch to calming acoustic or positive upbeat music to shift your mood.",
            "connection": "Talk things out calmly with someone supportive or write down your thoughts and let them go.",
        },
    ),
    "fear": (
        "Suggestions to feel safe, steady & happy",
        [
            "Remind yourself that you are safe in this moment—look around and name 5 steady objects near you.",
            "Relax your jaw and shoulders with slow, comfortable breaths so your nervous system can settle.",
            "Once grounded, do something comforting and familiar that helps you feel secure and happier.",
        ],
        {
            "mindfulness": "Ground yourself with slow breathing and focus on what is calm right around you.",
            "movement": "Plant both feet firmly on the floor and gently stretch your arms overhead.",
            "music": "Listen to a familiar, soothing track that makes you feel safe and at ease.",
            "connection": "Call or text a trusted person—you never have to face heavy moments alone.",
        },
    ),
    "surprise": (
        "Suggestions to enjoy the moment & stay happy",
        [
            "Take a brief pause to absorb what caught you off guard and notice the positive side if you can.",
            "If it was a pleasant surprise, celebrate it; if unexpected stress, take one calm breath and reset.",
            "Share the surprising moment with a friend—talking or laughing about it brings instant lightness.",
        ],
        {
            "mindfulness": "Take 3 unhurried breaths to settle into the present moment.",
            "movement": "Roll your shoulders back and smile softly to signal relaxation to your body.",
            "music": "Put on cheerful background music to keep the energy positive.",
            "connection": "Tell someone close about what surprised you today.",
        },
    ),
    "disgust": (
        "Suggestions to refresh your mood & feel happy",
        [
            "Change your immediate environment—open a window for fresh air, splash cool water, or tidy your desk.",
            "Shift your attention toward something pleasant, clean, or inspiring that brings a smile back.",
            "Treat yourself to a comforting drink or a quick break doing something you genuinely enjoy.",
        ],
        {
            "mindfulness": "Notice 3 pleasant sights or scents around you to reset your senses.",
            "movement": "Step outside for a minute of fresh air and sunlight.",
            "music": "Play a bright, refreshing playlist to clear mental clutter.",
            "connection": "Share a lighthearted laugh or meme with a friend.",
        },
    ),
    "neutral": (
        "Suggestions to spark happiness today",
        [
            "Turn an ordinary moment into a bright one—step outside for sunlight, hydrate, or treat yourself to a short break.",
            "Pick one small hobby, creative spark, or fun task that reliably puts you in a good mood.",
            "Send a kind compliment to someone else; making someone's day is one of the fastest ways to feel happy.",
        ],
        {
            "mindfulness": "Think of one thing you are looking forward to today or this weekend.",
            "movement": "Stand up for a 60-second stretch to wake up your body and mood.",
            "music": "Queue an upbeat track to add positive energy to your space.",
            "connection": "Plan a quick coffee or chat with someone you enjoy being around.",
        },
    ),
    "sleepy": (
        "Suggestions to recharge & feel happy",
        [
            "Listen to your body—drink a glass of cold water, splash your face, or take a short 15-minute power rest if needed.",
            "Get 2 minutes of natural daylight and gentle stretching to boost alertness and brighten your mood.",
            "Keep your next task light and reward yourself with something enjoyable once you recharge.",
        ],
        {
            "mindfulness": "Rest your eyes away from screens for 2 calm minutes.",
            "movement": "Do a gentle standing stretch and take 5 energizing breaths by a window.",
            "music": "Play crisp, gentle upbeat music to softly lift your energy.",
            "connection": "Grab water or tea with a friend for a refreshing energy boost.",
        },
    ),
    "confused": (
        "Suggestions to find clarity & feel happy",
        [
            "Step back from overthinking for two minutes—clarity often arrives the moment you stop forcing an answer.",
            "Write down the single question or decision on your mind and break it into one tiny, doable step.",
            "Give yourself permission not to have everything figured out right now, and do one small thing you enjoy.",
        ],
        {
            "mindfulness": "Take 3 slow breaths and focus on just the next 10 minutes, not the whole week.",
            "movement": "Take a short walk around the room to clear mental fog.",
            "music": "Put on light instrumental focus music to organize your thoughts calmly.",
            "connection": "Ask a friend or mentor for a fresh perspective—a 2-minute chat can unlock clarity.",
        },
    ),
    "calm": (
        "Suggestions to nurture peace & happiness",
        [
            "Enjoy this steady, peaceful state—calmness is fertile ground for lasting happiness.",
            "Use this clear headspace to do something meaningful you love, like reading, sketching, or journaling.",
            "Carry this gentle rhythm into your next conversation or activity without rushing.",
        ],
        {
            "mindfulness": "Savor the quiet steadiness of this moment with one appreciative breath.",
            "movement": "Take a relaxed, mindful stroll without checking your phone.",
            "music": "Enjoy warm acoustic or nature-inspired melodies.",
            "connection": "Share a peaceful moment or warm check-in with someone you care about.",
        },
    ),
}

MOOD_PROFILES = {
    "happy": {
        "title": "Protect and share your positive momentum",
        "reflection": "It is wonderful that you are feeling uplifted right now. Noticing what supports your wellbeing helps build resilience for busier days.",
        "activities": {
            "mindfulness": "Write down one specific thing you appreciate about today.",
            "movement": "Enjoy a light walk or active break outside.",
            "music": "Play an uplifting playlist while you tackle your next task.",
            "connection": "Pass along a sincere compliment or thank-you message.",
        },
    },
    "calm": {
        "title": "Maintain steady balance",
        "reflection": "Feeling calm is a great foundation. A light rhythm of hydration, breaks, and gentle focus can help keep this steadiness going.",
        "activities": {
            "mindfulness": "Spend 60 seconds noticing your breathing without trying to change it.",
            "movement": "Do a gentle mobility stretch to keep tension away.",
            "music": "Enjoy soft ambient or acoustic sounds.",
            "connection": "Check in casually with a friend or colleague.",
        },
    },
    "grateful": {
        "title": "Anchor gratitude into your day",
        "reflection": "Gratitude strengthens emotional resilience. Taking a moment to name who or what helped you deepens that benefit.",
        "activities": {
            "mindfulness": "Reflect on one person or small comfort you are grateful for today.",
            "movement": "Take a mindful walk paying attention to details around you.",
            "music": "Listen to a nostalgic or heartwarming song.",
            "connection": "Tell someone directly why you appreciated them recently.",
        },
    },
    "tired": {
        "title": "Prioritize low-friction rest",
        "reflection": "Fatigue affects mood, focus, and patience. Treating tiredness as a signal for rest—not a personal flaw—helps you recover faster.",
        "activities": {
            "mindfulness": "Rest your eyes away from screens for 2 minutes.",
            "movement": "Drink a glass of water and do a slow seated stretch.",
            "music": "Switch to soft, low-tempo instrumental sound.",
            "connection": "Keep obligations light and let others know if you need time to recharge.",
        },
    },
    "stressed": {
        "title": "Lower the pressure one step at a time",
        "reflection": "When stress builds up, everything can feel urgent at once. Narrowing down to just one small, manageable next step helps restore control.",
        "activities": {
            "mindfulness": "Take 4 slow rounds of calm breathing (4s in, 4s hold, 4s out, 4s hold).",
            "movement": "Step away from your desk for a 3-minute brisk walk or shoulder release.",
            "music": "Use calm lo-fi or rain sounds to reduce sensory clutter.",
            "connection": "Ask for clarity or share one piece of the workload with someone you trust.",
        },
    },
    "anxious": {
        "title": "Come back to the present moment",
        "reflection": "Anxiety often pulls attention toward uncertain 'what-ifs.' Grounding your senses in what is physically around you right now can help quiet the spiral.",
        "activities": {
            "mindfulness": "Name 5 things you see, 4 you feel, and 3 you hear right now.",
            "movement": "Press your feet firmly into the ground and slowly roll your shoulders back.",
            "music": "Listen to slow, steady, familiar audio with a predictable rhythm.",
            "connection": "Message someone safe just to stay connected—you do not have to explain everything.",
        },
    },
    "sad": {
        "title": "Be gentle with yourself right now",
        "reflection": "Heavy or low moods can make even small tasks feel exhausting. Aim for gentle care and small comforting steps that help lift your spirit.",
        "activities": {
            "mindfulness": "Try 4-6 breathing with a soft, unhurried exhale.",
            "movement": "Open a curtain for daylight or take a slow 5-minute walk.",
            "music": "Play soothing, uplifting music at a comfortable volume.",
            "connection": "Reach out to a trusted friend, loved one, or support line if you want company.",
        },
    },
    "overwhelmed": {
        "title": "Pause and shrink the moment",
        "reflection": "Feeling overwhelmed is a sign your bandwidth is full. You do not need to solve the whole week today—just focus on the next 10 minutes.",
        "activities": {
            "mindfulness": "Try 4-7-8 calming breaths to dial down nervous-system overload.",
            "movement": "Step into a quieter space and relax your hands and jaw.",
            "music": "Reduce noise—choose soft nature sounds or quiet rest.",
            "connection": "Pick one task to defer or ask someone trusted for practical help.",
        },
    },
}

CRISIS_KEYWORDS = (
    "suicide",
    "kill myself",
    "end my life",
    "want to die",
    "self harm",
    "self-harm",
    "hurt myself",
    "no reason to live",
    "end it all",
)


def get_cascade(name):
    with _lock:
        if name not in _cascades:
            path = os.path.join(cv2.data.haarcascades, name)
            _cascades[name] = cv2.CascadeClassifier(path)
        return _cascades[name]


def is_onnx_ready():
    return ORT_AVAILABLE and os.path.exists(MODEL_PATHS["hsemotion"])


def is_keras_model_ready(model_name):
    return TF_AVAILABLE and model_name in {"cnn", "mobilenetv2"} and os.path.exists(MODEL_PATHS[model_name])


def resolve_model_name(requested):
    requested = (requested or "auto").strip().lower()
    if requested == "auto":
        if is_onnx_ready():
            return "hsemotion"
        if is_keras_model_ready("mobilenetv2"):
            return "mobilenetv2"
        if is_keras_model_ready("cnn"):
            return "cnn"
        return "opencv"
    if requested not in {"hsemotion", "opencv", "cnn", "mobilenetv2"}:
        raise ValueError("Unknown model option. Choose auto, hsemotion, opencv, cnn, or mobilenetv2.")
    return requested


def get_onnx_session():
    if not ORT_AVAILABLE:
        raise FileNotFoundError("onnxruntime is not installed. Switch Model to 'Auto' or 'OpenCV'.")
    path = MODEL_PATHS["hsemotion"]
    if not os.path.exists(path):
        raise FileNotFoundError(f"ONNX model file not found: {path}.")
    with _lock:
        if "hsemotion" not in _onnx_sessions:
            _onnx_sessions["hsemotion"] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return _onnx_sessions["hsemotion"]


def get_keras_model(model_name):
    if not TF_AVAILABLE:
        raise FileNotFoundError(
            "TensorFlow is not installed in this environment. Switch Model to 'Auto' or 'HSEmotion Deep Facial AI'."
        )
    with _lock:
        if model_name not in _models:
            path = MODEL_PATHS[model_name]
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Trained model file not found: {path}. Switch Model to 'Auto' or train it with train.py first."
                )
            _models[model_name] = tf_load_model(path)
        return _models[model_name]


def decode_image(file_bytes):
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return np.array(image)


def detect_face(rgb_image):
    """Detect the primary face with OpenCV Haar cascades; fall back to full image."""
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    equalized = cv2.equalizeHist(gray)
    height, width = gray.shape

    faces = get_cascade("haarcascade_frontalface_default.xml").detectMultiScale(
        equalized, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    if len(faces) == 0:
        faces = get_cascade("haarcascade_frontalface_alt2.xml").detectMultiScale(
            equalized, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
        )

    face_found = len(faces) > 0
    face_box = None
    if face_found:
        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        margin = int(0.06 * max(w, h))
        x1, y1 = max(0, x - margin), max(0, y - margin)
        x2, y2 = min(width, x + w + margin), min(height, y + h + margin)
        crop = rgb_image[y1:y2, x1:x2]
        face_box = {
            "x": round((x / width) * 100, 1),
            "y": round((y / height) * 100, 1),
            "w": round((w / width) * 100, 1),
            "h": round((h / height) * 100, 1),
        }
    else:
        crop = rgb_image

    return crop, face_found, face_box


def compute_facial_cues(crop_rgb):
    """Measure eye openness, brow tension, and brow asymmetry on the face crop."""
    resized = cv2.resize(crop_rgb, (160, 160), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    eq = cv2.equalizeHist(gray)

    upper = eq[:88, 16:144]
    brow_left = eq[26:66, 28:78]
    brow_right = eq[26:66, 82:132]
    brow_zone = eq[28:68, 36:124]

    eyes = get_cascade("haarcascade_eye.xml").detectMultiScale(
        upper, scaleFactor=1.1, minNeighbors=4, minSize=(16, 16)
    )
    eye_openness = min(1.0, len(eyes) / 2.0)

    brow_lap = float(cv2.Laplacian(brow_zone, cv2.CV_64F).var())
    brow_tension = min(1.0, brow_lap / 2200.0)

    left_var = float(cv2.Laplacian(brow_left, cv2.CV_64F).var())
    right_var = float(cv2.Laplacian(brow_right, cv2.CV_64F).var())
    brow_asymmetry = abs(left_var - right_var) / (left_var + right_var + 1e-5)

    return {
        "eyes_count": len(eyes),
        "eye_openness": eye_openness,
        "brow_tension": brow_tension,
        "brow_asymmetry": brow_asymmetry,
        "eq": eq,
    }


def predict_with_hsemotion(crop_rgb):
    """Run pre-trained AffectNet HSEmotion ONNX model and map cleanly to the 10 classes."""
    sess = get_onnx_session()
    img = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normed = (img - mean) / std
    inp = np.transpose(normed, (2, 0, 1))[None].astype(np.float32)

    input_name = sess.get_inputs()[0].name
    logits = sess.run(None, {input_name: inp})[0][0]
    shifted = logits - np.max(logits)
    probs8 = np.exp(shifted)
    probs8 = probs8 / np.sum(probs8)

    raw = dict(zip(HSEMOTION_LABELS, [float(p) for p in probs8]))
    cues = compute_facial_cues(crop_rgb)

    p_neutral = raw["neutral"]
    p_contempt = raw["contempt"]

    # Partition subtle low-arousal states (sleepy, confused, calm, neutral) without overriding strong emotions.
    sleepy_weight = 0.55 if cues["eyes_count"] == 0 and cues["brow_tension"] < 0.45 else 0.04
    confused_weight = min(0.55, 0.15 + 0.55 * cues["brow_asymmetry"] + 0.25 * cues["brow_tension"])
    calm_weight = 0.48 if cues["eyes_count"] >= 1 and cues["brow_tension"] < 0.4 else 0.12

    neutral_rem = max(0.15, 1.0 - sleepy_weight - calm_weight - 0.15)
    norm_sub = sleepy_weight + confused_weight * 0.35 + calm_weight + neutral_rem

    scores10 = {
        "happy": raw["happy"],
        "sad": raw["sad"],
        "angry": raw["angry"],
        "fear": raw["fear"],
        "surprise": raw["surprise"],
        "disgust": raw["disgust"],
        "sleepy": p_neutral * (sleepy_weight / norm_sub),
        "confused": p_contempt * 0.78 + p_neutral * ((confused_weight * 0.35) / norm_sub) + raw["fear"] * 0.05,
        "calm": p_neutral * (calm_weight / norm_sub) + p_contempt * 0.05,
        "neutral": p_neutral * (neutral_rem / norm_sub) + p_contempt * 0.17,
    }

    total = sum(scores10.values()) or 1.0
    return np.array([scores10[c] / total for c in CLASSES], dtype=np.float64)


def predict_with_opencv(crop_rgb, face_found):
    """Fallback OpenCV facial-feature baseline when ONNX/Keras weights are absent."""
    cues = compute_facial_cues(crop_rgb)
    eq = cues["eq"]
    upper = eq[:88, 16:144]
    lower = eq[82:, 20:140]
    mouth_zone = eq[102:145, 40:120]

    smiles = get_cascade("haarcascade_smile.xml").detectMultiScale(
        lower, scaleFactor=1.35, minNeighbors=16, minSize=(24, 14)
    )
    smile_area = sum(w * h for (_, _, w, h) in smiles) / float(lower.shape[0] * lower.shape[1])
    smile_strength = min(1.0, len(smiles) * 0.38 + smile_area * 2.4)

    brow_tension = cues["brow_tension"]
    brow_asym = cues["brow_asymmetry"]
    eye_score = cues["eye_openness"]

    mouth_edges_h = np.abs(cv2.Sobel(mouth_zone, cv2.CV_64F, 0, 1, ksize=3)).mean()
    mouth_edges_v = np.abs(cv2.Sobel(mouth_zone, cv2.CV_64F, 1, 0, ksize=3)).mean()
    mouth_ratio = mouth_edges_h / (mouth_edges_v + 1e-5)

    upper_bright = float(upper.mean()) / 255.0
    lower_bright = float(lower.mean()) / 255.0
    contrast = float(eq.std()) / 90.0

    logits = np.array([
        0.5 + 2.2 * smile_strength * (1.0 - brow_tension) + 0.3 * eye_score,           # happy
        0.7 + 1.0 * brow_tension + 0.8 * max(0.0, 0.55 - lower_bright),                # sad
        0.6 + 1.5 * brow_tension + (0.4 if smile_strength == 0 else 0.0),              # angry
        0.5 + 0.9 * eye_score + 0.7 * brow_tension + 0.3 * max(0.0, contrast - 0.5),   # fear
        0.5 + 0.9 * eye_score + 0.7 * max(0.0, mouth_ratio - 1.15) + 0.3 * upper_bright,  # surprise
        0.3 + 0.8 * brow_tension + 0.4 * max(0.0, 1.0 - eye_score),                    # disgust
        1.5 + 0.5 * (1.0 - smile_strength) + 0.3 * (1.0 - brow_tension),               # neutral
        0.4 + (1.3 if cues["eyes_count"] == 0 else 0.0) + 0.3 * (1.0 - contrast),      # sleepy
        0.5 + 1.1 * brow_asym + 0.4 * brow_tension,                                    # confused
        1.2 + 0.6 * eye_score + 0.5 * (1.0 - brow_tension),                            # calm
    ], dtype=np.float64)

    if not face_found:
        logits[6] += 0.8

    shifted = logits - np.max(logits)
    probs = np.exp(shifted)
    return probs / np.sum(probs)


def expand_fer7_to_10(probs7):
    """Map 7-class FER2013 Keras output onto the 10 MindCare categories."""
    raw = dict(zip(FER7_CLASSES, [float(p) for p in probs7]))
    out = {c: 0.0 for c in CLASSES}
    for k, v in raw.items():
        out[k] = v
    # Reserve small proportional slices of neutral for calm/sleepy/confused
    out["calm"] = raw["neutral"] * 0.28
    out["sleepy"] = raw["neutral"] * 0.08
    out["confused"] = raw["neutral"] * 0.10
    out["neutral"] = raw["neutral"] * 0.54
    total = sum(out.values()) or 1.0
    return np.array([out[c] / total for c in CLASSES], dtype=np.float64)


def predict_bytes(file_bytes, requested_model="auto"):
    rgb = decode_image(file_bytes)
    crop, face_found, face_box = detect_face(rgb)
    model_name = resolve_model_name(requested_model)

    if model_name == "hsemotion":
        probabilities = predict_with_hsemotion(crop)
    elif model_name == "opencv":
        probabilities = predict_with_opencv(crop, face_found)
    else:
        size = IMAGE_SIZES[model_name]
        resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
        batch = np.expand_dims(resized.astype("float32"), axis=0)
        model = get_keras_model(model_name)
        probs7 = model.predict(batch, verbose=0)[0]
        probabilities = expand_fer7_to_10(probs7)

    index = int(np.argmax(probabilities))
    label = CLASSES[index]
    title, items, categories = SUGGESTIONS[label]

    return {
        "expression": label,
        "confidence": round(float(probabilities[index]) * 100, 1),
        "scores": {name: round(float(probabilities[i]) * 100, 1) for i, name in enumerate(CLASSES)},
        "model_used": model_name,
        "model_label": MODEL_LABELS[model_name],
        "suggestion_title": title,
        "suggestions": items,
        "activity_categories": categories,
        "face_found": bool(face_found),
        "face_box": face_box,
        "notice": (
            "A face was detected and framed automatically."
            if face_found
            else "No clear face was detected; the analyzer evaluated the full image. Try a well-lit, front-facing photo."
        ),
        "disclaimer": (
            "This is an AI facial-expression estimate, not a clinical assessment or measure of your inner feelings."
        ),
    }


def analyze_reflection_note(note, mood):
    lowered = note.lower()
    crisis_detected = any(phrase in lowered for phrase in CRISIS_KEYWORDS)

    themes = []
    if any(w in lowered for w in ("sleep", "tired", "exhausted", "insomnia", "fatigue")):
        themes.append("Rest & sleep recovery came up in your note—keep your next step low-effort.")
    if any(w in lowered for w in ("exam", "study", "work", "deadline", "project", "pressure")):
        themes.append("Work or academic pressure looks present—breaking tasks into 10-minute blocks can help.")
    if any(w in lowered for w in ("alone", "lonely", "isolated", "miss", "nobody")):
        themes.append("Connection matters right now—even a brief low-stakes message to someone you trust can ease isolation.")
    if any(w in lowered for w in ("grateful", "thankful", "proud", "excited", "better")):
        themes.append("There are meaningful sparks of progress or gratitude in what you wrote.")

    if not themes:
        themes.append(f"Thank you for pausing to check in with yourself while feeling {mood}.")

    return crisis_detected, themes


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/predict")
def predict():
    try:
        model_name = request.form.get("model", "auto")
        image_file = request.files.get("image")
        if not image_file or not image_file.filename:
            return jsonify({"error": "Please choose an image first."}), 400
        if image_file.mimetype not in {"image/jpeg", "image/png", "image/webp"}:
            return jsonify({"error": "Please upload a JPG, PNG, or WEBP image."}), 400
        file_bytes = image_file.read()
        result = predict_bytes(file_bytes, model_name)
        extension = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[image_file.mimetype]
        filename = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}{extension}"
        with open(os.path.join(UPLOAD_FOLDER, filename), "wb") as handle:
            handle.write(file_bytes)
        return jsonify(result)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": f"Could not process this image: {exc}"}), 400


@app.post("/predict-camera")
def predict_camera():
    try:
        payload = request.get_json(force=True) or {}
        data_url = payload.get("image", "")
        model_name = payload.get("model", "auto")
        if "," not in data_url:
            return jsonify({"error": "Invalid camera image."}), 400
        file_bytes = base64.b64decode(data_url.split(",", 1)[1])
        return jsonify(predict_bytes(file_bytes, model_name))
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Camera prediction failed")
        return jsonify({"error": f"Could not process camera image: {exc}"}), 400


@app.post("/api/checkin")
def mood_checkin():
    payload = request.get_json(silent=True) or {}
    mood = str(payload.get("mood", "calm")).strip().lower()
    if mood not in MOOD_PROFILES:
        mood = "calm"

    try:
        energy = max(1, min(5, int(payload.get("energy", 3))))
    except (TypeError, ValueError):
        energy = 3

    note = str(payload.get("note", "")).strip()[:1000]
    profile = MOOD_PROFILES[mood]
    crisis_detected, themes = analyze_reflection_note(note, mood)

    energy_tip = (
        "Your energy is low right now—prioritize hydration, rest, and gentle pacing."
        if energy <= 2
        else "You have steady energy to channel into one small positive action."
        if energy >= 4
        else "A balanced pace with short breaks will serve you well right now."
    )

    return jsonify({
        "mood": mood,
        "energy": energy,
        "title": profile["title"],
        "reflection": profile["reflection"],
        "energy_tip": energy_tip,
        "themes": themes,
        "activities": profile["activities"],
        "crisis_detected": crisis_detected,
        "crisis_message": (
            "It sounds like you may be carrying something really heavy right now. You do not have to carry it alone—please reach out to someone you trust or connect with a free, confidential crisis counselor using the support helplines link at the bottom of the page."
            if crisis_detected
            else ""
        ),
    })


CHAT_REPLIES = (
    (("hello", "hi", "hii", "hey"), "Hello! I am the MindCare assistant. Ask me about stress, anxiety, sleep, low mood, or how to use this app."),
    (("stress", "stressed", "pressure", "exam", "deadline", "work"), "Stress feels lighter in small steps. Pick one task, work on it for 10 minutes, then take a short break."),
    (("anxious", "anxiety", "panic", "worried", "nervous"), "Try box breathing: inhale 4 seconds, hold 4, exhale 4, hold 4. Repeat four times."),
    (("sleep", "insomnia", "tired"), "Keep a regular bedtime, put screens away 30 minutes before, and keep the room dark and cool."),
    (("sad", "low", "lonely", "alone", "depressed"), "I am sorry you are feeling this way. A short message to someone you trust or a brief walk can help. If it continues, please speak with a mental health professional."),
    (("angry", "anger", "frustrated"), "Pause before reacting. Take slow breaths with a longer exhale, or step away for a few minutes."),
    (("photo", "upload", "camera", "expression"), "Open the Expression AI tab to upload a photo or use your camera. Uploaded photos are saved on the server; camera captures are not."),
    (("thanks", "thank"), "You are welcome. Take care of yourself."),
)


CHAT_SYSTEM = (
    "You are the assistant inside MindCare AI, a student-built mental-wellness web app. "
    "Answer any question helpfully, briefly and in plain text without Markdown, in the user's language. "
    "You are not a therapist or doctor and do not diagnose. If someone may be at risk of harming themselves "
    "or others, respond warmly and give helplines: India Tele-MANAS 14416, USA and Canada 988, findahelpline.com. "
    "The app has an Expression AI tab (photo upload or camera capture), a Mood Check-in tab with a downloadable "
    "wellness plan, a Meditation tab with breathing, laughing and neck relaxation videos, and a Models & Privacy tab. Uploaded photos are saved on the server; camera captures are not. "
    "You cannot see photos. You only receive the expression estimate, which can be wrong."
)


def ask_gemini(history, message, photo):
    system = CHAT_SYSTEM
    if isinstance(photo, dict) and photo.get("expression") in CLASSES:
        system += (
            f" The user's latest photo was estimated as '{photo['expression']}' "
            f"with {str(photo.get('confidence'))[:6]}% confidence."
        )
    contents = [
        {"role": "model" if item["role"] == "assistant" else "user",
         "parts": [{"text": str(item.get("content", ""))[:4000]}]}
        for item in (history if isinstance(history, list) else [])[-10:]
        if isinstance(item, dict) and item.get("role") in ("user", "assistant") and item.get("content")
    ]
    while contents and contents[0]["role"] != "user":
        contents.pop(0)
    contents.append({"role": "user", "parts": [{"text": message}]})

    with genai.Client(api_key=os.getenv("GEMINI_API_KEY"), http_options=types.HttpOptions(timeout=60000)) as client:
        models = [os.getenv("GEMINI_MODEL", "gemini-3.8-flash"), "gemini-3.5-flash", "gemini-3.5-flash-lite"]
        for position, model in enumerate(models):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(system_instruction=system),
                )
                break
            except genai.errors.APIError:
                if position == len(models) - 1:
                    raise
    return (response.text or "").strip()


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    original = str(payload.get("message", "")).strip()[:500]
    message = original.lower()
    if not message:
        return jsonify({"error": "Please type a question."}), 400
    if any(phrase in message for phrase in CRISIS_KEYWORDS):
        return jsonify({"reply": "You do not have to face this alone. In India call Tele-MANAS on 14416; in the USA or Canada call or text 988. If you are in immediate danger, contact emergency services. The support helplines link at the bottom of the page has more."})
    try:
        reply = ask_gemini(payload.get("history"), original, payload.get("photo"))
        if reply:
            return jsonify({"reply": reply})
    except Exception:
        app.logger.exception("Gemini chat failed; using built-in replies")
    words = set(re.findall(r"[a-z]+", message))
    # Greetings are checked last so "hi, I feel stressed" gets the stress reply.
    for keywords, reply in CHAT_REPLIES[1:] + CHAT_REPLIES[:1]:
        if words.intersection(keywords):
            return jsonify({"reply": reply})
    return jsonify({"reply": "I can only answer simple wellness questions. Try asking about stress, anxiety, sleep, low mood, anger, or photo upload."})


@app.get("/health")
def health():
    evaluations = {}
    for name, path in EVAL_PATHS.items():
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    evaluations[name] = json.load(handle)
            except (OSError, json.JSONDecodeError):
                pass

    default_model = resolve_model_name("auto")
    return jsonify({
        "status": "ok",
        "app": "MindCare AI",
        "onnx_available": ORT_AVAILABLE,
        "tensorflow_available": TF_AVAILABLE,
        "active_default_model": default_model,
        "models_available": {
            "auto": True,
            "hsemotion": is_onnx_ready(),
            "opencv": True,
            "cnn": is_keras_model_ready("cnn"),
            "mobilenetv2": is_keras_model_ready("mobilenetv2"),
        },
        "categories": CLASSES,
        "evaluations": evaluations,
    })


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "Image is larger than the 8 MB limit. Please choose a smaller photo."}), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=False)
