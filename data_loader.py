"""
WeTalk data loader — dataset-agnostic on purpose.

The proposal says DynASL-24 is: 3,600 examples, 24 signs, 25 frames each,
MediaPipe landmarks. It does NOT say the file format or landmark set, so this
loader accepts the common cases and REPORTS what it actually found, instead
of assuming:

  Accepted inputs (in data/):
    - DynASL-24 consolidated files (Zenodo 21462002): X_data.npy
      (3600, 25, 285) + y_labels.npy (sign-name strings) + label_map.json
      [handled first, 2026-11-05]
    - a single .npz with arrays X (n, 25, features) and y (n,)  [preferred]
    - a single .npy X file + a labels file (y.npy, or labels.csv with a label column)
    - a folder of .npy files, one per example, named <sign>_<id>.npy
      (each file shape (25, features))
    - a .csv where each row is one example: label, then 25*features values

  Output:
    - X: float32 array, shape (n, 25, features), NaN replaced by 0.0
      (missing MediaPipe landmarks are NaN in many datasets — 0 after
      normalisation is the documented choice; change it here if the group
      decides on interpolation instead, and note it in the report)
    - y: int array, shape (n,), 0..23
    - labels: list of 24 sign names, in index order

  Normalisation: per-feature mean/std computed on TRAIN data only, saved
  alongside the model by train.py. This file only centres/scales with the
  supplied stats when given them; by default it just reports raw stats.

  Split: stratified train/val/test, default 68/12/20 — the paper's split
  (Farhan et al. 2026, Algorithm 1 / Table II: 102 train / 18 val /
  30 test per sign; test = 720 total, the set the paper reports 98% on).
  Using it keeps our results comparable with the published ones.

Usage:
    python3 data_loader.py --data data/
    python3 data_loader.py --data data/ --split 0.7 0.15 0.15
"""
import argparse
import csv
import json
import os
import sys

import numpy as np


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    keys = list(d.keys())
    x_key = next((k for k in ("X", "x", "data", "features") if k in d), None)
    y_key = next((k for k in ("y", "labels", "label") if k in d), None)
    if x_key is None:
        raise ValueError(f"{path}: no X array found, keys are {keys}")
    X = np.asarray(d[x_key], dtype=np.float32)
    y = np.asarray(d[y_key]) if y_key else None
    labels = None
    for lk in ("label_names", "classes", "signs"):
        if lk in d:
            labels = [str(v) for v in np.asarray(d[lk]).tolist()]
    return X, y, labels


def load_folder(folder):
    files = sorted(f for f in os.listdir(folder) if f.endswith(".npy"))
    if not files:
        return None
    seqs, names = [], []
    for f in files:
        seqs.append(np.load(os.path.join(folder, f)).astype(np.float32))
        names.append(f.rsplit("_", 1)[0])
    labels = sorted(set(names))
    idx = {s: i for i, s in enumerate(labels)}
    return np.stack(seqs), np.array([idx[n] for n in names]), labels


def load_csv(path):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header = rows[0]
    # First column is the label if it is not numeric.
    try:
        float(header[0])
        has_header, data_rows = False, rows
    except ValueError:
        has_header, data_rows = True, rows[1:]
    labels_raw = [r[0] for r in data_rows]
    vals = np.array([[float(v) for v in r[1:]] for r in data_rows], dtype=np.float32)
    labels = sorted(set(labels_raw))
    idx = {s: i for i, s in enumerate(labels)}
    y = np.array([idx[s] for s in labels_raw])
    n_frames = 25
    if vals.shape[1] % n_frames != 0:
        raise ValueError(f"{path}: {vals.shape[1]} values is not a multiple of 25 frames")
    X = vals.reshape(len(vals), n_frames, -1)
    return X, y, labels


def load_dataset(data_dir):
    # DynASL-24 consolidated files (Zenodo record 21462002, DOI
    # 10.5281/zenodo.21462002, found 2026-11-05):
    #   X_data.npy   (3600, 25, 285) float32
    #   y_labels.npy (3600,) sign-name strings
    #   label_map.json sign name -> integer index
    # This branch must run first: the generic .npy scan below would
    # otherwise try to stack X_data.npy and y_labels.npy together.
    x_path = os.path.join(data_dir, "X_data.npy")
    y_path = os.path.join(data_dir, "y_labels.npy")
    if os.path.exists(x_path) and os.path.exists(y_path):
        X = np.load(x_path).astype(np.float32)
        y_raw = np.load(y_path, allow_pickle=True)
        y_str = [str(v) for v in np.asarray(y_raw).tolist()]
        map_path = os.path.join(data_dir, "label_map.json")
        if os.path.exists(map_path):
            with open(map_path) as fh:
                name_to_idx = {k: int(v) for k, v in json.load(fh).items()}
            labels = [None] * len(name_to_idx)
            for name, i in name_to_idx.items():
                labels[i] = name
        else:
            labels = sorted(set(y_str))
            name_to_idx = {s: i for i, s in enumerate(labels)}
        y = np.array([name_to_idx[s] for s in y_str], dtype=np.int64)
        return X, y, labels

    # Optional explicit label list (one sign per line, index order).
    labels_file = os.path.join(data_dir, "labels.txt")
    labels = None
    if os.path.exists(labels_file):
        with open(labels_file) as fh:
            labels = [line.strip() for line in fh if line.strip()]

    for name in os.listdir(data_dir):
        path = os.path.join(data_dir, name)
        if name.endswith(".npz"):
            X, y, found = load_npz(path)
            return X, y, found or labels
        if name.endswith(".npy") and name.lower() not in ("y.npy", "labels.npy"):
            # Could be a single X file, or a folder-style set handled below.
            if os.path.exists(os.path.join(data_dir, "y.npy")):
                X = np.load(path).astype(np.float32)
                return X, np.load(os.path.join(data_dir, "y.npy")), labels
    folder = load_folder(data_dir)
    if folder is not None:
        X, y, found = folder
        return X, y, found
    for name in os.listdir(data_dir):
        if name.endswith(".csv"):
            X, y, found = load_csv(os.path.join(data_dir, name))
            return X, y, found or labels
    raise FileNotFoundError(
        f"No dataset found in {data_dir}. Put DynASL-24 files there first."
    )


def stratified_split(X, y, ratios, seed=42):
    """Return (X_train, y_train, ... ) keeping each sign's share in each split."""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(round(n * ratios[0]))
        n_va = int(round(n * ratios[1]))
        tr.extend(idx[:n_tr])
        va.extend(idx[n_tr:n_tr + n_va])
        te.extend(idx[n_tr + n_va:])
    tr, va, te = np.array(tr), np.array(va), np.array(te)
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", nargs=3, type=float, default=[0.68, 0.12, 0.20])
    args = ap.parse_args()
    if abs(sum(args.split) - 1.0) > 1e-6:
        sys.exit("Split ratios must sum to 1.0")

    X, y, labels = load_dataset(args.data)
    print(f"Loaded: X shape {X.shape}  (examples, frames, features)")
    print(f"Missing (NaN) values: {int(np.isnan(X).sum())} / {X.size}")
    if y is None:
        print("No labels found — add labels.txt or a y file. Cannot split.")
        return
    X = np.nan_to_num(X, nan=0.0).astype(np.float32)
    print(f"Labels ({len(labels) if labels else 'unknown'}): {labels}")
    uniq, counts = np.unique(y, return_counts=True)
    print("Examples per sign:", dict(zip(uniq.tolist(), counts.tolist())))
    if X.shape[1] != 25:
        print(f"WARNING: frames per example is {X.shape[1]}, proposal says 25.")
    if len(uniq) != 24:
        print(f"WARNING: {len(uniq)} signs found, proposal says 24.")
    (Xtr, ytr), (Xva, yva), (Xte, yte) = stratified_split(X, y, args.split)
    print(f"Split 68/12/20 (stratified, paper split): train {len(ytr)}, val {len(yva)}, test {len(yte)}")
    print("Train feature mean (first 5):", Xtr.mean(axis=(0, 1))[:5])
    print("Train feature std  (first 5):", Xtr.std(axis=(0, 1))[:5])


if __name__ == "__main__":
    main()
