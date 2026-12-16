"""
WeTalk recorder for the ORIGINAL 24 DynASL signs - record them with
YOUR OWN hand, in the exact same 285-feature format the model was
trained on, so the model learns your hand for all 24 signs.

Why record signs the model already knows? The proposal says the model
is trained on DynASL-24 (3,600 examples, 24 signs) - and it is: the
live model already has all 24 labels. But those 3,600 examples are
other people's hands. Live on your hand, only 7 signs are proven
accurate so far (Hello, No, Please, Thanks, Fine, HowAreYou,
GoodMorning). Recording your own takes of the 24 signs - the same
thing that worked for HowAreYou and GoodMorning - adds your hand to
each sign, so the model stops guessing from other signers only.

THE 24 SIGNS (same order as the model, indices 0-23):
    Bad, Book, Bus, Busy, Correct, Father, Fine, Finish, Forget, Go,
    Good, Happy, Hello, Help, More, Mother, No, Not, Please, Sad,
    School, Thanks, Wrong, Yes

Run in the "We Talk" folder, with the venv active, one person at a time:
    .venv/bin/python record_orig24.py --repeats 20

That is 24 signs x 20 takes = 480 takes - too much for one sitting.
Do it in batches: the script saves after EVERY take and resumes
where you stopped, so record a few signs at a time, for example:
    .venv/bin/python record_orig24.py --signs Hello,No,Please,Thanks,Fine,Yes --repeats 20
    .venv/bin/python record_orig24.py --signs Good,Help,Book,Bus,Busy,Go --repeats 20
    .venv/bin/python record_orig24.py --signs Bad,Correct,Father,Finish,Forget,Happy --repeats 20
    .venv/bin/python record_orig24.py --signs More,Mother,Not,Sad,School,Wrong --repeats 20

Keys in the camera window:
    SPACE = record this sign (25 frames, about 2 seconds of signing)
    S     = skip this sign for now
    Q     = quit (everything recorded so far is already saved)

Output: recordings_new/Sahil24.npz with X (n, 25, 285), y (n,) and
the sign names. y uses indices 0-23 - the SAME labels as the
original data, so these takes are added to the signs the model
already knows. This file is separate from recordings_new/Sahil.npz
(which holds the 2 new phrase signs) - do not mix them up.

Sign each sign the same way every time, at the same speed, with the
same hand (right hand, palm to camera, plain background, good light).
A sign done differently every take teaches the model nothing.

After recording:
    1. Send me Sahil24.npz - I will merge it with the original
       DynASL-24 data (3,600) plus Sahil.npz (38 takes of HowAreYou
       and GoodMorning) into data_mixed26_all24/ (4,118 examples,
       26 signs) and make the Colab v4 notebook.
    2. Retrain in Colab with train.py (same as before, GRU, 30 epochs).
    3. Replace models/gru_model.keras and models/feature_config.json
       with the new ones, and test live: sign each of the 24 and see
       if the model gets them right.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_285 import _make_landmarkers, extract_from_tasks  # noqa: E402

# Original 24 signs, in model index order (0-23), from data/label_map.json.
ORIG_LABELS = [
    "Bad", "Book", "Bus", "Busy", "Correct", "Father", "Fine", "Finish",
    "Forget", "Go", "Good", "Happy", "Hello", "Help", "More", "Mother",
    "No", "Not", "Please", "Sad", "School", "Thanks", "Wrong", "Yes",
]

BASE_INDEX = 0  # these are the original labels 0-23, not new signs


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
                    help="Comma-separated signs to record; default is all 24 original signs")
    ap.add_argument("--repeats", type=int, default=20,
                    help="Takes per sign (default 20, same as HowAreYou/GoodMorning)")
    ap.add_argument("--out", default="recordings_new",
                    help="Folder for the .npz files (default recordings_new/)")
    ap.add_argument("--pose-model", default="pose_landmarker_lite.task")
    ap.add_argument("--hand-model", default="hand_landmarker.task")
    args = ap.parse_args()

    if args.signs:
        wanted = [s.strip() for s in args.signs.split(",") if s.strip()]
        unknown = [s for s in wanted if s not in ORIG_LABELS]
        if unknown:
            sys.exit(f"Unknown sign(s): {unknown}. Use the exact names: {ORIG_LABELS}")
        signs = wanted
    else:
        signs = list(ORIG_LABELS)
    print(f"Recording {len(signs)} original signs x {args.repeats} takes for {args.person}")
    print("These are the 24 signs the model already knows - this adds YOUR hand to each one.")

    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        sys.exit(f"Install first: pip install mediapipe opencv-python  ({exc})")

    out_path = os.path.join(args.out, f"{args.person}24.npz")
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
            label_i = BASE_INDEX + ORIG_LABELS.index(sign)
            for rep in range(1, args.repeats + 1):
                action = None
                while action is None:
                    ok, frame = cap.read()
                    if not ok:
                        sys.exit("Webcam stopped.")
                    cv2.putText(frame, f"{sign}  ({rep}/{args.repeats})",
                                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                    cv2.putText(frame, "SPACE = record  |  S = skip  |  Q = quit",
                                (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                    cv2.imshow(f"WeTalk original-24 recorder - {args.person}", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 32:
                        action = "record"
                    elif key in (ord("s"), ord("S")):
                        action = "skip"
                    elif key in (ord("q"), ord("Q")):
                        action = "quit"
                if action == "quit":
                    save_person(out_path, seqs, y_idx, ORIG_LABELS)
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
                    cv2.putText(frame, f"Recording {sign}: {len(sequence)}/25",
                                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.imshow(f"WeTalk original-24 recorder - {args.person}", frame)
                    cv2.waitKey(1)
                if len(sequence) == 25:
                    seqs.append(np.stack(sequence).astype(np.float32))
                    y_idx.append(label_i)
                    save_person(out_path, seqs, y_idx, ORIG_LABELS)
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
