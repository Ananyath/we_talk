"""
WeTalk backend — FastAPI, wired to the trained GRU model.

Model choice (2026-11-10, test set, 720 samples):
  GRU  96.25% accuracy — WINNER, used here
  LSTM 93.19% accuracy
Live test so far (new signer, 2026-11-10): Hello, No, Please work
reliably; Thanks/Yes/Good/Help are confused with similar signs
(Fine/Wrong/Not/School/Bad). That is honest error analysis for the
report — the model was trained on the dataset signer only, so a new
signer is harder. The interface does not depend on which signs work:
it shows whatever the model predicts, and a retrained model can be
swapped in later by replacing gru_model.keras.

Endpoints:
  GET  /health        -> model status, which model file, labels
  GET  /labels        -> the 24 sign labels
  POST /predict       -> {sequence: [[features...], ...]} (25 x 285)
                         Returns a prediction ONLY if a trained model
                         and feature_config.json exist. Otherwise 503
                         — it never invents a prediction.
  POST /predict_frames -> {frames: ["data:image/jpeg;base64,..." x 25]}
                         Sign in the browser: the website records 25
                         frames from its own camera and sends them
                         here. Features are extracted with the exact
                         same Python code as live_client.py
                         (extract_285.py), so the sequence matches
                         training exactly — no separate camera window.
  POST /predict_letter -> {frame: "data:image/jpeg;base64,..."} (ONE frame)
                         Fingerspelling: one static hand shape -> one
                         letter A-Z, or null. Never returns a
                         confidence — the demo shows no percentages.
  GET  /letters        -> the 26 fingerspelling letters (A-Z)
  POST /message       -> {from: "speaker"|"signer", text} — add a
                         spoken/typed message to the history.
  POST /correct       -> {predicted, corrected} — stores a user
                         correction for the error analysis.
  POST /clear         -> clear history + corrections (fresh demo)
  GET  /history       -> conversation history + corrections so far
  POST /speak         -> {text} — speaks via pyttsx3 if installed,
                         else returns text for the browser to speak.
  GET  /              -> serves frontend/index.html

Run (in the "We Talk" folder, venv active):
    pip install fastapi uvicorn
    uvicorn backend.app:app --port 8000
    # then open http://127.0.0.1:8000/
    # signing happens in the browser now (demo page -> Start signing).
    # live_client.py still works as a backup (separate camera window).
"""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
CONFIG_PATH = MODELS / "feature_config.json"
# GRU won on the test set, so it is first. chosen_model.keras is kept
# for backwards compatibility if you copy a model to that name.
MODEL_CANDIDATES = ["chosen_model.keras", "gru_model.keras", "lstm_model.keras"]

app = FastAPI(title="WeTalk")
history: list[dict] = []
corrections: list[dict] = []

_model = None
_config = None
_model_file = None


def load_model():
    """Load once, lazily. Returns (model, config) or (None, None)."""
    global _model, _config, _model_file
    if _model is not None:
        return _model, _config
    if not CONFIG_PATH.exists():
        return None, None
    with open(CONFIG_PATH) as fh:
        _config = json.load(fh)
    chosen = None
    for name in MODEL_CANDIDATES:
        if (MODELS / name).exists():
            chosen = MODELS / name
            break
    if chosen is None:
        return None, _config
    import tensorflow as tf  # imported here so /health works without TF
    _model = tf.keras.models.load_model(chosen)
    _model_file = chosen.name
    return _model, _config


class PredictRequest(BaseModel):
    sequence: list[list[float]]


class MessageRequest(BaseModel):
    model_config = {"populate_by_name": True}
    from_: str = Field(default="speaker", alias="from")
    text: str


class CorrectRequest(BaseModel):
    predicted: str
    corrected: str


class SpeakRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    model, config = load_model()
    if config is None:
        return {"status": "no-model",
                "detail": "No feature_config.json yet — run train.py first."}
    if model is None:
        return {"status": "config-only",
                "detail": "Config found but no model file — put "
                          "gru_model.keras (or lstm_model.keras) in models/."}
    return {"status": "ready", "model": _model_file,
            "labels": config["labels"],
            "n_frames": config["n_frames"],
            "n_features": config["n_features"]}


@app.get("/labels")
def labels():
    _, config = load_model()
    if config is None:
        return {"labels": []}
    return {"labels": config["labels"]}


@app.post("/predict")
def predict(req: PredictRequest):
    model, config = load_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="No trained model loaded yet. Put gru_model.keras in models/ first.")
    return _predict_sequence(model, config, req.sequence)


def _predict_sequence(model, config, seq):
    """Run the model on one (n_frames, n_features) sequence.

    Shared by /predict (sequence from live_client.py) and
    /predict_frames (frames from the browser). Appends the result to
    the conversation history as the signer.
    """
    import numpy as np
    arr = np.array(seq, dtype=np.float32)
    if arr.shape != (config["n_frames"], config["n_features"]):
        raise HTTPException(
            status_code=400,
            detail=f"Sequence shape {arr.shape} does not match training "
                   f"({config['n_frames']}, {config['n_features']}). "
                   "Live landmarks must match the dataset exactly.")
    mean = np.array(config["train_mean"], dtype=np.float32)
    std = np.array(config["train_std"], dtype=np.float32)
    probs = model.predict(((arr - mean) / std)[np.newaxis, :, :], verbose=0)[0]
    i = int(probs.argmax())
    result = {"predicted": config["labels"][i],
              "confidence": float(probs[i])}
    history.append({"from": "signer", "text": result["predicted"],
                    "confidence": result["confidence"]})
    return result


_landmarkers = None


def load_landmarkers():
    """Load the MediaPipe Pose + Hand landmarkers once, lazily."""
    global _landmarkers
    if _landmarkers is not None:
        return _landmarkers
    import sys
    sys.path.insert(0, str(ROOT))
    from extract_285 import _make_landmarkers
    pose_path = ROOT / "pose_landmarker_lite.task"
    hand_path = ROOT / "hand_landmarker.task"
    missing = [str(p) for p in (pose_path, hand_path) if not p.exists()]
    if missing:
        raise HTTPException(
            status_code=503,
            detail="MediaPipe task model file(s) missing: " + ", ".join(missing))
    _landmarkers = _make_landmarkers(str(pose_path), str(hand_path))
    return _landmarkers


class PredictFramesRequest(BaseModel):
    frames: list[str]  # data URLs or raw base64 JPEGs, exactly n_frames


@app.post("/predict_frames")
def predict_frames(req: PredictFramesRequest):
    """Sign in the browser: 25 JPEG frames -> prediction.

    The website records the frames from its own camera and sends them
    here. Feature extraction uses the exact same Python code as
    live_client.py (extract_285.py), so the sequence matches training
    exactly — no separate camera window is needed.
    """
    model, config = load_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="No trained model loaded yet. Put gru_model.keras in models/ first.")
    n = config["n_frames"]
    if len(req.frames) != n:
        raise HTTPException(
            status_code=400,
            detail=f"Send exactly {n} frames, got {len(req.frames)}.")
    pose_lm, hand_lm = load_landmarkers()
    import base64
    import cv2
    import mediapipe as mp
    from extract_285 import extract_from_tasks
    seq = []
    for data_url in req.frames:
        b64 = data_url.split(",", 1)[-1]  # strip "data:image/jpeg;base64," if present
        try:
            raw = base64.b64decode(b64)
        except Exception:
            raise HTTPException(status_code=400, detail="A frame is not valid base64.")
        import numpy as np
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="A frame could not be decoded as an image.")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        feats = extract_from_tasks(pose_lm.detect(mp_image), hand_lm.detect(mp_image))
        seq.append(feats.tolist())
    return _predict_sequence(model, config, seq)


# --- Fingerspelling (A-Z) — added 2026-11-24 -------------------------
# DLQ EfficientNet-B0 (timm), 29 classes: A-Z + space/delete/nothing.
# NOTE (2026-11-24 night): the first pick, Hugging Face EfficientNet-B0
# (abdollahhh/asl-sign-language-efficientnet-b0, "99.02%"), was LOAD-TESTED
# on the VM and scored 3.1% (4/130) on its own training dataset using the
# model card's own pipeline code — random chance. Its published number
# does not reproduce, so it is NOT used. DLQ is the pick instead: 97.75%
# accuracy on a leakage-safe frame-range split, and the most honest live
# pipeline of all candidates. The crop + preprocessing below copy DLQ's
# own code exactly (src/crop.py, app/webcam_speller.py, src/model.py):
# square bbox with 0.62 margin on EACH side, letterbox resize to 224,
# ImageNet mean/std normalisation. The demo rule still applies: no
# confidence/percentage is ever returned to the browser — the threshold
# below is server-side only.
FINGER_MODEL_PATH = MODELS / "dlq-efficientnet-b0" / "efficientnet_b0_targeted.pt"
FINGER_CLASSES = ([chr(c) for c in range(ord("A"), ord("Z") + 1)]
                  + ["space", "delete", "nothing"])
FINGER_THRESHOLD = 0.30  # DLQ's own default: higher suppressed everything live
FINGER_MARGIN = 0.62     # DLQ training-derived margin, per side
FINGER_IMG_SIZE = 224
FINGER_MEAN = (0.485, 0.456, 0.406)
FINGER_STD = (0.229, 0.224, 0.225)
_finger = None  # timm model


def _build_finger_model():
    """timm EfficientNet-B0 + Dropout(0.3) -> Linear(1280, 29), as DLQ trains it."""
    import timm
    import torch.nn as nn
    base = timm.create_model("efficientnet_b0", pretrained=False,
                             num_classes=0, global_pool="avg")
    head = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 29))
    return nn.Sequential(base, head)


def load_fingerspelling():
    """Load the DLQ fingerspelling model once, lazily."""
    global _finger
    if _finger is not None:
        return _finger
    if not FINGER_MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Fingerspelling model missing: copy "
                   "models/dlq-efficientnet-b0/efficientnet_b0_targeted.pt "
                   "into models/ first.")
    try:
        import torch
        import timm  # noqa: F401  (the model is built with timm)
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Fingerspelling needs torch + timm: run "
                   "pip install torch timm in the venv first. "
                   f"({exc})")
    import torch
    ckpt = torch.load(str(FINGER_MODEL_PATH), map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = _build_finger_model()
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="Fingerspelling checkpoint does not fit the "
                   "EfficientNet-B0 model. "
                   f"({str(exc).splitlines()[0]})")
    model.eval()
    _finger = model
    return _finger


def _square_bbox_with_margin(x0, y0, x1, y1, w, h, margin):
    """Expand a bbox to a square, add margin on each side, clamp to image.

    DLQ's src/crop.py square_bbox_with_margin, copied exactly: margin is
    the fraction of the tight bbox side added on EVERY edge, so 0.62 turns
    a 160-px hand box into a 160*(1+2*0.62)=358-px square crop.
    """
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0)
    side *= 1.0 + 2.0 * margin
    half = side / 2.0
    nx0 = int(max(0, round(cx - half)))
    ny0 = int(max(0, round(cy - half)))
    nx1 = int(min(w, round(cx + half)))
    ny1 = int(min(h, round(cy + half)))
    return nx0, ny0, nx1, ny1


def _resize_square(img_bgr, size=FINGER_IMG_SIZE):
    """Resize any crop to size x size, letterboxed to keep aspect ratio.

    DLQ's src/crop.py resize_square, copied exactly.
    """
    import cv2
    import numpy as np
    if img_bgr.size == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    h, w = img_bgr.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def _normalize_chw(img_bgr):
    """BGR uint8 HxWx3 -> normalised RGB float32 CxHxW ready for the model.

    DLQ's src/crop.py normalize_chw, copied exactly: BGR->RGB, /255,
    ImageNet mean/std.
    """
    import cv2
    import numpy as np
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.asarray(FINGER_MEAN, dtype=np.float32)
    std = np.asarray(FINGER_STD, dtype=np.float32)
    rgb = (rgb - mean) / std
    return np.transpose(rgb, (2, 0, 1)).copy()


def _crop_hand(rgb, hand_result):
    """DLQ-framed hand crop (224x224 BGR), or None if no hand was found.

    rgb: HxWx3 uint8 RGB numpy array.
    hand_result: MediaPipe HandLandmarker result (IMAGE mode).
    The model was trained on this framing, so the whole frame is never
    classified — a missing hand returns None instead.
    """
    if not hand_result.hand_landmarks:
        return None
    import cv2
    h, w = rgb.shape[:2]
    best = None
    for landmarks in hand_result.hand_landmarks:
        xs = [p.x * w for p in landmarks]
        ys = [p.y * h for p in landmarks]
        box = (min(xs), min(ys), max(xs), max(ys))
        area = (box[2] - box[0]) * (box[3] - box[1])
        if best is None or area > best[0]:
            best = (area, box)
    _, (x0, y0, x1, y1) = best
    bx0, by0, bx1, by1 = _square_bbox_with_margin(
        x0, y0, x1, y1, w, h, FINGER_MARGIN)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return _resize_square(bgr[by0:by1, bx0:bx1])


def _predict_letter_from_rgb(rgb):
    """One RGB frame -> letter or None. Raises 503 if model/hand files missing."""
    import mediapipe as mp
    _, hand_lm = load_landmarkers()
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    crop = _crop_hand(rgb, hand_lm.detect(mp_image))
    if crop is None:
        return None
    model = load_fingerspelling()
    import torch
    x = torch.from_numpy(_normalize_chw(crop)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    score, idx = float(probs.max()), int(probs.argmax())
    if score < FINGER_THRESHOLD:
        return None
    name = FINGER_CLASSES[idx]
    # The three control classes are not letters: space/delete/nothing
    # never become a letter. (The frontend's Space / Delete buttons
    # cover those actions instead.)
    if idx >= 26:
        return None
    return name


class PredictLetterRequest(BaseModel):
    frame: str  # data URL or raw base64 JPEG, one frame


@app.post("/predict_letter")
def predict_letter(req: PredictLetterRequest):
    """Fingerspelling: one JPEG frame -> one letter (A-Z) or null.

    Static hand shape only — one frame is enough. Returns
    {"letter": "H"} or {"letter": null} (no hand, too weak to trust,
    or a control gesture). Never returns a confidence — the demo shows
    no percentages.
    """
    import base64
    import cv2
    import numpy as np
    b64 = req.frame.split(",", 1)[-1]
    try:
        raw = base64.b64decode(b64)
    except Exception:
        raise HTTPException(status_code=400, detail="Frame is not valid base64.")
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Frame could not be decoded as an image.")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return {"letter": _predict_letter_from_rgb(rgb)}


@app.get("/letters")
def letters():
    """The 26 fingerspelling letters the model supports (A-Z)."""
    return {"letters": FINGER_CLASSES[:26]}


@app.post("/message")
def message(req: MessageRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty message.")
    who = req.from_ if req.from_ in ("speaker", "signer") else "speaker"
    history.append({"from": who, "text": req.text.strip()})
    return {"ok": True, "history": len(history)}


@app.post("/correct")
def correct(req: CorrectRequest):
    corrections.append({"predicted": req.predicted, "corrected": req.corrected})
    # Fix the last history entry so the conversation shown is correct.
    for entry in reversed(history):
        if entry.get("text") == req.predicted:
            entry["text"] = req.corrected
            entry["corrected_from"] = req.predicted
            break
    return {"ok": True, "corrections_recorded": len(corrections)}


@app.post("/clear")
def clear():
    history.clear()
    corrections.clear()
    return {"ok": True}


@app.get("/history")
def get_history():
    return {"history": history, "corrections": corrections}


@app.post("/speak")
def speak(req: SpeakRequest):
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(req.text)
        engine.runAndWait()
        return {"spoken": True, "text": req.text}
    except Exception as exc:  # pyttsx3 missing: browser speaks instead
        return {"spoken": False, "text": req.text,
                "detail": f"Server TTS unavailable ({exc}); use browser speech."}


FRONTEND = ROOT / "frontend" / "index.html"
if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND.parent)), name="static")


@app.get("/")
def index():
    if FRONTEND.exists():
        return FileResponse(str(FRONTEND))
    return {"detail": "Frontend not built yet. API is at /health, /predict, /history."}
