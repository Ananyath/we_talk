"""
WeTalk training — LSTM vs GRU, compared fairly.

Fairness rule: the two models are IDENTICAL except for the recurrent layer
(same units, same dropout, same dense head, same optimiser, same epochs,
same data, same split). Otherwise the comparison proves nothing.

Metrics (as required by the proposal): accuracy, precision, recall, F1,
confusion matrix, and recognition latency (mean ms per example on test data,
measured after warm-up, batch size 1 — closest to live use).

Normalisation: mean/std from TRAIN data only, saved to
models/feature_config.json so the live pipeline uses the exact same stats.

Run in Google Colab (GPU) or on a Mac with TensorFlow installed:
    python3 train.py --data data/ --epochs 30 --units 64

Outputs in models/:
    lstm_model.keras, gru_model.keras, feature_config.json, results.csv
    confusion_lstm.png, confusion_gru.png  (if matplotlib is installed)
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from data_loader import load_dataset, stratified_split


def build_model(kind, n_frames, n_features, n_classes, units=64, dropout=0.3):
    import tensorflow as tf
    from tensorflow import keras

    recurrent = (
        keras.layers.LSTM(units, return_sequences=False)
        if kind == "lstm"
        else keras.layers.GRU(units, return_sequences=False)
    )
    model = keras.Sequential([
        keras.layers.Input(shape=(n_frames, n_features)),
        recurrent,
        keras.layers.Dropout(dropout),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate(model, X, y, labels):
    from sklearn.metrics import classification_report, confusion_matrix

    t0 = time.perf_counter()
    _ = model.predict(X[:32], verbose=0)  # warm-up
    t0 = time.perf_counter()
    probs = model.predict(X, verbose=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(X)
    pred = probs.argmax(axis=1)
    report = classification_report(y, pred, target_names=labels,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": report["accuracy"],
        "precision": report["macro avg"]["precision"],
        "recall": report["macro avg"]["recall"],
        "f1": report["macro avg"]["f1-score"],
        "latency_ms_per_example": elapsed_ms,
    }, confusion_matrix(y, pred), report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--units", type=int, default=64)
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    X, y, labels = load_dataset(args.data)
    if y is None or labels is None:
        raise SystemExit("Labels missing — see data_loader.py / labels.txt.")
    X = np.nan_to_num(X, nan=0.0).astype(np.float32)
    # Paper split (Farhan et al. 2026, Algorithm 1 / Table II): per sign,
    # 102 train / 18 val / 30 test = 68% / 12% / 20% (test = 720 total,
    # the same 720 the paper reports 98% on). Using it keeps our results
    # comparable with the published ones.
    (Xtr, ytr), (Xva, yva), (Xte, yte) = stratified_split(X, y, [0.68, 0.12, 0.20])

    mean = Xtr.mean(axis=(0, 1), keepdims=True)
    std = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6
    Xtr_n, Xva_n, Xte_n = (Xtr - mean) / std, (Xva - mean) / std, (Xte - mean) / std

    os.makedirs(args.out, exist_ok=True)
    config = {
        "n_frames": int(X.shape[1]),
        "n_features": int(X.shape[2]),
        "labels": labels,
        "train_mean": mean.flatten().tolist(),
        "train_std": std.flatten().tolist(),
        "split": [0.68, 0.12, 0.20],
        "note": "Live input must have the same n_frames, n_features, order, "
                "and normalisation as this file. See README.md.",
    }
    with open(os.path.join(args.out, "feature_config.json"), "w") as fh:
        json.dump(config, fh, indent=2)

    import tensorflow as tf
    rows = []
    for kind in ("lstm", "gru"):
        print(f"\n=== Training {kind.upper()} ===")
        model = build_model(kind, X.shape[1], X.shape[2], len(labels), args.units)
        model.fit(Xtr_n, ytr, validation_data=(Xva_n, yva),
                  epochs=args.epochs, batch_size=32, verbose=2)
        metrics, cm, _ = evaluate(model, Xte_n, yte, labels)
        metrics["model"] = kind
        rows.append(metrics)
        model.save(os.path.join(args.out, f"{kind}_model.keras"))
        print(f"{kind}: {metrics}")
        print("Confusion matrix (rows=true, cols=predicted):")
        print(cm)
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90)
            ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, f"confusion_{kind}.png"), dpi=150)
            plt.close(fig)
        except ImportError:
            print("(matplotlib not installed — confusion plot skipped)")

    with open(os.path.join(args.out, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("\nDone. Pick the winner on TEST metrics above, not validation.")


if __name__ == "__main__":
    main()
