"""
WeTalk live feature extractor — the exact 285-feature vector DynASL-24
was trained on, rebuilt from the source paper.

Source: Farhan, Haimer, Lamaamar & Ait Madi, "Dynamic Sign Language
Recognition: A Hybrid Approach Combining MediaPipe and LSTM",
CommIT Journal 20(2), 363-377, 2026. DOI 10.21512/commit.v20i2.14176.
Tables III (angles) and IV (distances) are copied from that paper;
the layout was VERIFIED against the real DynASL-24 files on 2026-11-05
(see verify_features.py — hand distances match exactly, hand angles
match on ~95% of frames, the rest differing only at the +/-180 deg
wrap boundary).

Feature layout per frame (285 values):
  [0:92]    pose coordinates: 23 landmarks x (x, y, z, visibility)
  [92:218]  hand coordinates: 2 hands x 21 landmarks x (x, y, z)
  [218:229] 11 pose angles
  [229:244] 15 angles for hand 0
  [244:259] 15 angles for hand 1
  [259:269] 10 pose distances
  [269:277] 8 distances for hand 0
  [277:285] 8 distances for hand 1

Landmark sets:
  - Pose: MediaPipe Pose landmarks 0-22 (face + shoulders/arms/hands,
    i.e. everything above the waist). The paper says 23 pose landmarks
    "corresponding to arms, hands, shoulders, and face" with landmarks
    below the waist eliminated; indices 0-22 are exactly that set, and
    every pose triplet/pair in Tables III/IV uses indices <= 22.
  - Hands: all 21 landmarks of each hand.

Angles (Eqs. 1-2 of the paper): for triplet (A, B, C) with B the vertex,
  angle = atan2(yC-yB, xC-xB) - atan2(yA-yB, xA-xB), in degrees, wrapped
  to [-180, 180], divided by 180  ->  [-1, 1]. 2D (x, y) only.
Distances (Eq. 3): sqrt((xA-xB)^2 + (yA-yB)^2). 2D (x, y) only.

THE POSE-COORDINATE PROBLEM — read this before using the live demo:
  In the released X_data.npy, features 0-91 are NOT 23 distinct pose
  landmarks. All 23 groups are IDENTICAL copies of a single 4-value
  point per frame (e.g. frame [0,0] of sample 0: x=0.499, y=2.777,
  z=0.655, visibility=0.0), with visibility always 0 and y averaging
  2.59 — outside MediaPipe's normalised [0,1] range. The angles and
  distances in the same files are genuine (they were computed from real,
  distinct pose landmarks — verified: recomputing the hand angles and
  distances from the stored hand coordinates reproduces the stored
  values), so the pose coordinates were most likely mangled when the
  authors saved them, while the angles/distances were computed earlier
  from the real landmarks. The paper does not say which single point
  was repeated, so NO live extractor can reproduce those 92 values
  exactly from the paper alone.
  What this extractor does about it: the pose-coordinate block is filled
  with the dataset's own mean pose point (POSE_FILL below, measured
  from X_data.npy: x=0.434, y=2.587, z=-0.042, visibility=0.001),
  repeated 23 times — the same value the model saw on average in
  training, so after train.py's standardisation those features sit at
  ~0 instead of becoming outliers. The pose GEOMETRY still reaches the
  model through the (real, live) pose angles and distances.
  Better options, in order: (1) email the authors
  (youssef.farhan@uit.ac.ma) and ask for the feature-extraction script
  or which pose point was stored; (2) after training, test the live demo
  with POSE_FILL set to a live point (e.g. the nose) and compare
  accuracy on known signs — keep whichever works better.

HAND ORDER — one more open point:
  Which of the two stored hand blocks is the signer's left vs right
  hand is not stated anywhere. This extractor puts the hand MediaPipe
  labels 'Left' first (same convention as collect_live.py). If live
  predictions are systematically wrong, try --swap-hands and keep the
  version that predicts known signs correctly.

Missing hand in a frame -> zeros for that hand (the dataset does the
same: e.g. sample 0, frame 0 has one all-zero hand block).

MEDIAPIPE VERSION NOTE (2026-11-10):
  The old mp.solutions Holistic API is gone: mediapipe 1.x removed it,
  and the 0.10.35 wheel for Python 3.14 ships without the solutions
  subpackage at all. This file therefore uses the MediaPipe Tasks API
  (PoseLandmarker + HandLandmarker), which needs two model files in
  this folder: pose_landmarker_lite.task and hand_landmarker.task.
  The old Holistic version is kept as extract_285_holistic.py.

Usage (live test with a trained model):
    python3 extract_285.py --model models/gru_model.keras
    SPACE = capture 25 frames and predict | Q = quit
"""
import argparse
import json
import math
import os
import sys

import numpy as np

# --- Tables III and IV of Farhan et al. 2026 (verified, see above) ---
POSE_ANGLE_TRIPLETS = [
    [1, 0, 4], [1, 3, 7], [4, 6, 8], [11, 12, 14], [12, 11, 13],
    [12, 14, 16], [11, 13, 15], [22, 16, 18], [21, 15, 17],
    [19, 11, 7], [20, 12, 8],
]
HAND_ANGLE_TRIPLETS = [
    [2, 3, 4], [5, 6, 7], [6, 7, 8], [9, 10, 11], [10, 11, 12],
    [13, 14, 15], [14, 15, 16], [17, 18, 19], [18, 19, 20],
    [4, 0, 8], [8, 0, 20], [16, 17, 20], [8, 5, 12], [4, 5, 20],
    [8, 13, 20],
]
POSE_DISTANCE_PAIRS = [
    [0, 7], [0, 8], [0, 20], [0, 19], [7, 8],
    [12, 20], [11, 19], [11, 12], [15, 16], [19, 20],
]
HAND_DISTANCE_PAIRS = [
    [0, 4], [0, 8], [0, 12], [0, 16], [0, 20], [4, 8], [4, 20], [8, 20],
]

POSE_LANDMARKS = list(range(23))  # MediaPipe Pose 0-22 (above the waist)

# Dataset mean of the (repeated) pose point, measured from X_data.npy
# on 2026-11-05: x=0.434, y=2.587, z=-0.042, visibility=0.001.
POSE_FILL = (0.434, 2.587, -0.042, 0.001)

POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "pose_landmarker/pose_landmarker_lite/float16/1/"
                  "pose_landmarker_lite.task")
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "hand_landmarker/hand_landmarker/float16/1/"
                  "hand_landmarker.task")


def _angle(a, b, c):
    """Signed angle at B for 2D points a, b, c; returns deg/180 in [-1, 1]."""
    rad = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0])
    deg = math.degrees(rad)
    deg = (deg + 180.0) % 360.0 - 180.0
    return deg / 180.0


def _distance(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def extract_frame(pose_xy, left_hand_xy, right_hand_xy, pose_fill=POSE_FILL):
    """Build one 285-feature vector.

    pose_xy: (23, 2) array of the 23 selected pose landmarks' (x, y),
        in MediaPipe Pose index order 0-22. May be None (no pose found).
    left_hand_xy / right_hand_xy: (21, 3) arrays of (x, y, z), or None.
    Returns a (285,) float32 array in the DynASL-24 layout.
    """
    feats = np.zeros(285, dtype=np.float32)
    # [0:92] pose coordinates: the repeated fill point (see module docstring).
    fill = np.array(pose_fill, dtype=np.float32)
    feats[0:92] = np.tile(fill, 23)
    # [92:218] hand coordinates, left hand first, then right hand.
    for hand_i, hand in enumerate((left_hand_xy, right_hand_xy)):
        if hand is not None:
            feats[92 + hand_i * 63: 92 + (hand_i + 1) * 63] = np.asarray(
                hand, dtype=np.float32).reshape(-1)
    # Angles and distances need real landmarks; missing -> zeros (as stored).
    if pose_xy is not None:
        pose_xy = np.asarray(pose_xy, dtype=np.float64)
        for i, (a, b, c) in enumerate(POSE_ANGLE_TRIPLETS):
            feats[218 + i] = _angle(pose_xy[a], pose_xy[b], pose_xy[c])
        for i, (a, b) in enumerate(POSE_DISTANCE_PAIRS):
            feats[259 + i] = _distance(pose_xy[a], pose_xy[b])
    for hand_i, hand in enumerate((left_hand_xy, right_hand_xy)):
        if hand is None:
            continue
        pts = np.asarray(hand, dtype=np.float64)[:, :2]
        for i, (a, b, c) in enumerate(HAND_ANGLE_TRIPLETS):
            feats[229 + hand_i * 15 + i] = _angle(pts[a], pts[b], pts[c])
        for i, (a, b) in enumerate(HAND_DISTANCE_PAIRS):
            feats[269 + hand_i * 8 + i] = _distance(pts[a], pts[b])
    return feats


def extract_from_tasks(pose_result, hand_result, swap_hands=False,
                       pose_fill=POSE_FILL):
    """Build one 285-feature vector from Tasks API landmarker results."""
    pose_xy = None
    if pose_result.pose_landmarks:
        lm = pose_result.pose_landmarks[0]
        pose_xy = np.array([[lm[i].x, lm[i].y] for i in POSE_LANDMARKS],
                           dtype=np.float64)
    hands = {"Left": None, "Right": None}
    for landmarks, handed in zip(hand_result.hand_landmarks,
                                 hand_result.handedness):
        name = handed[0].category_name  # "Left" or "Right"
        if name in hands:
            hands[name] = np.array([[p.x, p.y, p.z] for p in landmarks])
    first, second = ("Right", "Left") if swap_hands else ("Left", "Right")
    return extract_frame(pose_xy, hands[first], hands[second],
                         pose_fill=pose_fill)


def _make_landmarkers(pose_path, hand_path):
    """Create the Tasks API Pose + Hand landmarkers (IMAGE mode)."""
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    missing = [p for p in (pose_path, hand_path) if not os.path.exists(p)]
    if missing:
        sys.exit(
            "Missing MediaPipe task model file(s): " + ", ".join(missing) +
            "\nDownload them into this folder:\n"
            "  pose: " + POSE_MODEL_URL + "\n"
            "  hand: " + HAND_MODEL_URL)
    pose_lm = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=pose_path),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5))
    hand_lm = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=hand_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5))
    return pose_lm, hand_lm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="Trained .keras model to test live")
    ap.add_argument("--config", default="models/feature_config.json")
    ap.add_argument("--swap-hands", action="store_true",
                    help="Put the Right hand first (try if predictions are wrong)")
    ap.add_argument("--out", default=None, help="Save one captured sequence as .npy")
    ap.add_argument("--pose-model", default="pose_landmarker_lite.task",
                    help="PoseLandmarker .task file")
    ap.add_argument("--hand-model", default="hand_landmarker.task",
                    help="HandLandmarker .task file")
    args = ap.parse_args()

    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        sys.exit(f"Install first: pip install mediapipe opencv-python  ({exc})")

    config, model, mean, std = None, None, None, None
    if args.model:
        if not os.path.exists(args.config):
            sys.exit("No feature_config.json — run train.py first.")
        with open(args.config) as fh:
            config = json.load(fh)
        if config["n_features"] != 285:
            sys.exit(f"Training used {config['n_features']} features/frame, "
                     "but DynASL-24 live extraction gives 285.")
        import tensorflow as tf
        model = tf.keras.models.load_model(args.model)
        mean = np.array(config["train_mean"], dtype=np.float32)
        std = np.array(config["train_std"], dtype=np.float32)
        print("Live model loaded. Labels:", config["labels"])

    pose_lm, hand_lm = _make_landmarkers(args.pose_model, args.hand_model)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Could not open webcam (index 0).")

    print("SPACE = start 25-frame capture | Q = quit")
    sequence, recording = [], False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            pose_res = pose_lm.detect(mp_image)
            hand_res = hand_lm.detect(mp_image)
            feats = extract_from_tasks(pose_res, hand_res,
                                       swap_hands=args.swap_hands)
            if recording:
                sequence.append(feats)
                cv2.putText(frame, f"Recording {len(sequence)}/25",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                if len(sequence) >= 25:
                    arr = np.stack(sequence).astype(np.float32)
                    if model is not None:
                        x = (arr - mean) / std
                        pred = model.predict(x[np.newaxis, :, :], verbose=0)[0]
                        i = int(pred.argmax())
                        print(f"Predicted: {config['labels'][i]} "
                              f"({pred[i] * 100:.1f}%)")
                    elif args.out:
                        np.save(args.out, arr)
                        print(f"Saved {args.out}  shape {arr.shape}")
                    sequence, recording = [], False
            else:
                cv2.putText(frame, "Press SPACE to record",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("WeTalk — live capture (285 features)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 32:  # SPACE
                sequence, recording = [], True
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_lm.close()
        hand_lm.close()


if __name__ == "__main__":
    main()
