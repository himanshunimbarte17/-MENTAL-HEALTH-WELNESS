# MindCare AI — Empowering Mental Health Using AI

An interactive mental-wellness companion built with Flask, OpenCV, Pillow, and optional TensorFlow/Keras (Custom CNN and MobileNetV2). MindCare AI combines optional facial-expression insights, user-confirmed mood & reflection check-ins, guided breathing/grounding exercises, and accessible crisis-support resources.

> **Important limitation & safety notice:** Facial-expression classifiers cannot know a person's true inner emotional state—appearance is affected by lighting, pose, culture, context, and individual differences. MindCare AI is an educational and supportive wellness companion, **not** a clinical diagnosis, assessment, or medical treatment tool.

## 1. Features

- **Expression AI Check-in (`Expression AI`)**
  - Drag-and-drop or browse JPG, PNG, or WEBP photos (up to 8 MB).
  - Optional live webcam capture (requires explicit browser permission).
  - Automatic OpenCV Haar-cascade face detection with normalized bounding-box overlay and full-image fallback.
  - Works **immediately out of the box** via the built-in **OpenCV Feature Analyzer**, and automatically upgrades to **Custom CNN (48×48)** or **MobileNetV2 (96×96)** when TensorFlow `.keras` models are trained and available.
  - Displays 7-class probability scores and categorized supportive ideas (*Mindfulness*, *Movement*, *Music & Sound*, *Connection*).
- **User-Confirmed Mood & Reflection Check-in (`Mood Check-in`)**
  - Users choose how they actually feel (Calm, Happy, Grateful, Tired, Stressed, Anxious, Sad, Overwhelmed), energy level (1–5), and an optional reflection note.
  - Includes crisis-keyword awareness that surfaces free, confidential helpline resources when distress phrases appear.
  - Uploaded photos are saved in `uploads/`; check-in notes are not stored on the server; optional browser-only `localStorage` log with one-click clear.
- **Models & Privacy Transparency (`Models & Privacy`)**
  - Live `/health` engine availability status, architecture table, validation metrics viewer (`models/*_evaluation.json`), and ethical guidelines.
- **Need Support? Modal**
  - Always-accessible helpline directory (India Tele-MANAS `14416`, Kiran, USA/Canada `988`, UK `111`, global `findahelpline.com`).

## 2. Project structure

```text
EMPOWERING MENTAL HEALTH USING AI/
├── app.py
├── train.py
├── requirements.txt
├── Procfile
├── render.yaml
├── models/                   # Optional trained .keras models & evaluation JSONs
├── templates/index.html
└── static/
    ├── css/style.css
    └── js/app.js
```

## 3. Run immediately locally

Use Python 3.10 to install the full set of dependencies, including the optional TensorFlow training support:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser. MindCare AI runs immediately using the built-in OpenCV Feature Analyzer (`Auto` mode).

## 4. Optional: Train Custom CNN & MobileNetV2 (FER2013)

To train deep-learning models (requires Python 3.10 and `pip install -r requirements.txt`):

1. Download **FER2013** and arrange folders as `data/fer2013/train/<class>/` and `data/fer2013/validation/<class>/` (or `test/`) for the 7 classes: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`.
2. Run:

```bash
python train.py --data data/fer2013 --model both --epochs 25 --batch-size 64
```

This writes `models/emotion_cnn.keras`, `models/emotion_mobilenetv2.keras`, and `models/*_evaluation.json`, which `app.py` detects automatically on startup.

## 5. API Endpoints

- `GET /` — MindCare AI web application
- `GET /health` — Service status, available inference engines, and loaded evaluation summaries
- `POST /predict` — Multipart form (`image`, optional `model`: `auto` | `opencv` | `cnn` | `mobilenetv2`)
- `POST /predict-camera` — JSON body (`image` base64 data URL, optional `model`)
- `POST /api/checkin` — JSON body (`mood`, `energy`, `note`) returning tailored wellness guidance

## 6. Deploy to Render

1. Push the repository to GitHub (do not commit private images or FER2013 datasets).
2. In Render, create a **Web Service** (`render.yaml` is included).
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn --workers 1 --threads 4 --timeout 120 app:app`
5. Configure `MINDCARE_CNN_PATH` / `MINDCARE_MOBILE_PATH` if serving `.keras` artifacts, or deploy lightweight using the built-in OpenCV engine.
