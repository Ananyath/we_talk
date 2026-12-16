"""
WeTalk recorder for the NEW conversation phrases - record them in the
exact same 285-feature format the model was trained on, so they can be
added to the model by retraining.

NEW SIGNS (6 - Hi is NOT here, see below):
    HowAreYou       = "How are you?"
    WhatAboutYou    = "What about you?"
    GoodMorning     = "Good morning"
    GoodAfternoon   = "Good afternoon"
    GoodNight       = "Good night"
    YouAreWelcome   = "You're welcome"

Why only 6, not 7? "Hi" is the same sign as "Hello" in ASL, and Hello
is already in the model. Recording Hi as a separate sign would give the
model two labels for the exact same movement, and it would guess
between them at random. Use Hello for Hi.

Why these are hard: "How are you?", "Good morning" etc. are phrases,
not single signs - they are two signs in a row in about 2 seconds
(25 frames). Sign them the same way every time, at the same speed,
or the model will not learn them. If a phrase is too long for 25
frames, slow down and sign it in one smooth movement.

Run in the "We Talk" folder, with the venv active, one person at a time:
    python3 new_sign.py

Keys in the camera window:
    SPACE = record this sign (25 frames, about 2 seconds of signing)
    S     = skip this sign for now
    Q     = quit (everything recorded so far is already saved)

Output: recordings_new/<person>.npz with X (n, 25, 285), y (n,) and
the sign names. y uses indices 24-29, so they do NOT clash with the
old 24 signs (0-23). It saves after EVERY recording.

How many takes? At least 20 per sign, 30 is better. 6 signs x 20 takes
= 120 takes, about 30-45 minutes with rests. Record in 2 sessions if
you get tired - the script resumes where you stopped. If you can, get
one more person to record the same 6 signs too - the model learns a
new signer much better from 2 people than from 1.

After recording:
    1. Send me the .npz file(s) - I will merge them with the original
       DynASL-24 data (3,600 examples) and make a new training set
       with 30 signs.
    2. Retrain in Colab with train.py (same as before, GRU, 30 epochs).
    3. Replace models/gru_model.keras and models/feature_config.json
       with the new ones, and test live: sign each new phrase and see
       if the model gets it right.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_285 import _make_landmarkers, extract_from_tasks  # noqa: E402

# New signs only. Indices 24-29, continuing after the old 0-23.
NEW_LABELS = [
    "HowAreYou",
    "WhatAboutYou",
    "GoodMorning",
    "GoodAfternoon",
    "GoodNight",
    "YouAreWelcome",
]

DISPLAY = {
    "HowAreYou": "How are you?",
    "WhatAboutYou": "What about you?",
    "GoodMorning": "Good morning",
    "GoodAfternoon": "Good afternoon",
    "GoodNight": "Good night",
    "YouAreWelcome": "You're welcome",
}

BASE_INDEX = 24  # old model has labels 0-23


def load_existing(path):
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        return [a for a in d["X"]], [int(v) for v in d["y"]]
    return [], []


def save_person(path, seqs, labels_idx, label_names):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path,
             X=np.stack(seqs).astype(np.float32) if seqs else np.zeros((0, 25, 285), dtype=np.float32),
             y=np.array(labels_idx, dtype=np.int64),
             label_names=np.array(label_names))
    print(f"Saved {path}: {len(seqs)} examples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", default="Sahil",
                    help="Name of the person signing (one word, e.g. Sahil)")
    ap.add_argument("--signs", default=None,
                    help="Comma-separated signs to record; default is all 6 new signs")
    ap.add_argument("--repeats", type=int, default=20,
                    help="Takes per sign (default 20, 30 is better)")
    ap.add_argument("--out", default="recordings_new",
                    help="Folder for the .npz files (default recordings_new/)")
    ap.add_argument("--pose-model", default="pose_landmarker_lite.task")
    ap.add_argument("--hand-model", default="hand_landmarker.task")
    args = ap.parse_args()

    if args.signs:
        wanted = [s.strip() for s in args.signs.split(",") if s.strip()]
        unknown = [s for s in wanted if s not in NEW_LABELS]
        if unknown:
            sys.exit(f"Unknown sign(s): {unknown}. Use the exact names: {NEW_LABELS}")
        signs = wanted
    else:
        signs = list(NEW_LABELS)
    print(f"Recording {len(signs)} new signs x {args.repeats} takes for {args.person}")
    print("Hi is not recorded - it is the same sign as Hello, which the model already knows.")

    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        sys.exit(f"Install first: pip install mediapipe opencv-python  ({exc})")

    out_path = os.path.join(args.out, f"{args.person}.npz")
    seqs, y_idx = load_existing(out_path)
    if seqs:
        print(f"Resuming: {len(seqs)} examples already saved for {args.person}")

    pose_lm, hand_lm = _make_landmarkers(args.pose_model, args.hand_model)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Could not open webcam (index 0).")

    print("SPACE = record  |  S = skip  |  Q = quit (progress is saved)")
    try:
        for sign in signs:
            label_i = BASE_INDEX + NEW_LABELS.index(sign)
            display = DISPLAY[sign]
            for rep in range(1, args.repeats + 1):
                action = None
                while action is None:
                    ok, frame = cap.read()
                    if not ok:
                        sys.exit("Webcam stopped.")
                    cv2.putText(frame, f"{display}  ({rep}/{args.repeats})",
                                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                    cv2.putText(frame, "SPACE = record  |  S = skip  |  Q = quit",
                                (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                    cv2.imshow(f"WeTalk NEW signs recorder - {args.person}", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 32:
                        action = "record"
                    elif key in (ord("s"), ord("S")):
                        action = "skip"
                    elif key in (ord("q"), ord("Q")):
                        action = "quit"
                if action == "quit":
                    save_person(out_path, seqs, y_idx, NEW_LABELS)
                    return
                if action == "skip":
                    print(f"Skipped {sign} take {rep}")
                    continue
                sequence = []
                while len(sequence) < 25:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    feats = extract_from_tasks(pose_lm.detect(mp_image),
                                               hand_lm.detect(mp_image))
                    sequence.append(feats)
                    cv2.putText(frame, f"Recording {display}: {len(sequence)}/25",
                                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.imshow(f"WeTalk NEW signs recorder - {args.person}", frame)
                    cv2.waitKey(1)
                if len(sequence) == 25:
                    seqs.append(np.stack(sequence).astype(np.float32))
                    y_idx.append(label_i)
                    save_person(out_path, seqs, y_idx, NEW_LABELS)
                    print(f"Recorded {sign} take {rep}  (total {len(seqs)})")
                else:
                    print(f"Take failed ({len(sequence)} frames) - try again")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_lm.close()
        hand_lm.close()

    print(f"\nDone: {len(seqs)} examples for {args.person} in {out_path}")
    print("Next: send me this .npz file, and I will merge + retrain in Colab.")


if __name__ == "__main__":
    main()
