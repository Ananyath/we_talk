"""Merge Sahil's own takes of the ORIGINAL 24 signs with DynASL-24
for retraining (26 signs).

Reads:
  - the original data/ (3,600 examples, 24 signs, 150 each)
  - recordings_new/Sahil24.npz from record_orig24.py: Sahil's own
    takes of the 24 original signs, labels 0-23 - these are ADDED
    to the same signs (each sign goes from 150 to 170 examples
    with 20 takes), NOT new labels.
  - recordings_new/Sahil.npz from new_sign.py: the 38 takes of the
    2 new phrase signs (HowAreYou = 24, GoodMorning = 25).

Writes data_mixed26_all24/ (X_data.npy + y_labels.npy +
label_map.json) in the exact format data_loader.py / train.py expect.

Label order is the SAME as the current live 26-sign model:
original 24 keep indices 0-23, then HowAreYou = 24,
GoodMorning = 25. No remapping - the new feature_config.json will
carry this order, so the live demo reads it correctly.

Expected totals with 20 takes per original sign:
  3,600 + 480 + 38 = 4,118 examples
  split train 2800 / val 494 / test 824 (68/12/20)

Run on the VM (or anywhere with the data):  python3 merge_all24.py
Then in Colab, train with:  python3 train.py --data data_mixed26_all24/
"""
import collections
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
NPZ24 = os.path.join(BASE, "recordings_new", "Sahil24.npz")
NPZ_NEW = os.path.join(BASE, "recordings_new", "Sahil.npz")
OUT = os.path.join(BASE, "data_mixed26_all24")

NEW = ["HowAreYou", "GoodMorning"]


def load_npz(path, label_names_expected):
    if not os.path.exists(path):
        sys.exit(f"Missing file: {path}\nRecord it first, then run this merge again.")
    d = np.load(path, allow_pickle=True)
    X = np.asarray(d["X"], dtype=np.float32)
    y = np.asarray(d["y"], dtype=np.int64)
    names = [str(v) for v in np.asarray(d["label_names"]).tolist()]
    return X, y, names


def main():
    with open(os.path.join(DATA, "label_map.json")) as fh:
        name_to_idx = {k: int(v) for k, v in json.load(fh).items()}
    labels_orig = [None] * len(name_to_idx)
    for name, i in name_to_idx.items():
        labels_orig[i] = name
    labels = labels_orig + NEW

    X_orig = np.load(os.path.join(DATA, "X_data.npy")).astype(np.float32)
    y_str_orig = [str(v) for v in
                  np.load(os.path.join(DATA, "y_labels.npy"),
                          allow_pickle=True).tolist()]

    # Sahil's own takes of the 24 original signs (labels 0-23).
    X_24, y_24, names_24 = load_npz(NPZ24, labels_orig)
    y_str_24 = [names_24[int(v)] for v in y_24]
    assert set(y_str_24) <= set(labels_orig), f"unexpected labels: {set(y_str_24)}"
    assert X_24.shape[1:] == (25, 285), f"bad shape {X_24.shape}"

    # Sahil's 2 new phrase signs (labels 24-25 in the recorder).
    X_new, y_new, names_new = load_npz(NPZ_NEW, NEW)
    y_str_new = [names_new[int(v) - 24] for v in y_new]
    keep = [i for i, s in enumerate(y_str_new) if s in NEW]
    X_new = X_new[keep]
    y_str_new = [y_str_new[i] for i in keep]
    assert set(y_str_new) <= set(NEW), f"unexpected new labels: {set(y_str_new)}"
    assert X_new.shape[1:] == (25, 285), f"bad new shape {X_new.shape}"

    X = np.concatenate([X_orig, X_24, X_new], axis=0)
    y_str = y_str_orig + y_str_24 + y_str_new

    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, "X_data.npy"), X)
    np.save(os.path.join(OUT, "y_labels.npy"), np.array(y_str))
    with open(os.path.join(OUT, "label_map.json"), "w") as fh:
        json.dump({n: i for i, n in enumerate(labels)}, fh, indent=2)

    print(f"Merged: {X.shape}  ({len(y_str)} examples) -> {OUT}/")
    print(f"  original DynASL-24: {len(y_str_orig)}")
    print(f"  Sahil's own takes of the 24 originals: {dict(collections.Counter(y_str_24))}")
    print(f"  new phrase signs: {dict(collections.Counter(y_str_new))}")
    print(f"  labels ({len(labels)}): {labels}")
    print(f"  per-sign counts: {dict(collections.Counter(y_str))}")
    print("Feature-space sanity check (should be close):")
    print(f"  old mean {X_orig.mean():.4f} std {X_orig.std():.4f} | "
          f"Sahil24 mean {X_24.mean():.4f} std {X_24.std():.4f} | "
          f"new-sign mean {X_new.mean():.4f} std {X_new.std():.4f}")
    print("\nNext: python3 train.py --data data_mixed26_all24/  (in Colab, T4 GPU)")


if __name__ == "__main__":
    main()
