"""Simple ECG heartbeat classifier: one 1D CNN (TensorFlow/Keras) on MIT-BIH.

Usage:
    python ecg_cnn.py --data data/mitdb --epochs 100

Input : the MIT-BIH folder with <record>.dat, <record>.hea, <record>.atr files.
Output: test accuracy and per-class precision/recall/F1, and features.csv with the
        prediction and extracted features of every test beat.
"""
import os
import argparse
import csv
import numpy as np
import wfdb
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

FS = 360
HALF = 100                                   # beat window: 100 samples before and after R-peak
CLASSES = ["N", "S", "V", "F", "Q"]
AAMI = {"N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
        "A": "S", "a": "S", "J": "S", "S": "S",
        "V": "V", "E": "V", "F": "F",
        "/": "Q", "f": "Q", "Q": "Q"}
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]     # training records
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]     # test records (other patients)


def load_record(folder, rec):
    """Return beats (n, 2*HALF) and features of one record, read from its three files."""
    path = os.path.join(folder, str(rec))
    rd = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    names = rd.sig_name
    ch = names.index("MLII") if "MLII" in names else 0
    sig = np.nan_to_num(rd.p_signal[:, ch])
    beats, labels, samples, syms = [], [], [], []
    for i, (s, sym) in enumerate(zip(ann.sample, ann.symbol)):
        if sym not in AAMI or s - HALF < 0 or s + HALF > len(sig):
            continue
        w = sig[s - HALF:s + HALF]
        beats.append((w - w.mean()) / (w.std() + 1e-8))     # per-beat z-score
        labels.append(CLASSES.index(AAMI[sym]))
        samples.append(s)
        syms.append(sym)
    return (np.array(beats, dtype=np.float32), np.array(labels), np.array(samples),
            syms, sig)


def load_split(folder, records):
    X, y, meta = [], [], []
    for r in records:
        if not os.path.isfile(os.path.join(folder, f"{r}.atr")):
            print(f"  record {r} skipped (files missing)")
            continue
        beats, labels, samples, syms, sig = load_record(folder, r)
        X.append(beats); y.append(labels)
        meta += [(r, int(s), sym, sig) for s, sym in zip(samples, syms)]
    return np.concatenate(X), np.concatenate(y), meta


def build_model():
    m = keras.Sequential([
        layers.Input((2 * HALF, 1)),
        layers.Conv1D(32, 7, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 5, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dropout(0.3),
        layers.Dense(len(CLASSES), activation="softmax"),
    ])
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def report(y, pred):
    acc = float(np.mean(y == pred))
    print(f"\nTEST accuracy: {100 * acc:.2f}%")
    base = np.bincount(y).max() / len(y)
    print(f"Baseline (always predict the most common class): {100 * base:.2f}%")
    print(f"{'class':>6} {'precision':>10} {'recall':>8} {'F1':>8} {'support':>8}")
    for i, c in enumerate(CLASSES):
        tp = np.sum((pred == i) & (y == i)); fp = np.sum((pred == i) & (y != i))
        fn = np.sum((pred != i) & (y == i))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        print(f"{c:>6} {p:10.3f} {r:8.3f} {f1:8.3f} {int(np.sum(y == i)):8d}")
    return acc


def extract_features(meta, y, pred, conf, test_idx):
    """Features for each test beat, extracted after prediction."""
    rows = []
    for k, i in enumerate(test_idx):
        rec, s, sym, sig = meta[i]
        w = sig[s - HALF:s + HALF]
        peak = np.max(np.abs(w))
        width_ms = 1000 * np.sum(np.abs(w) > 0.5 * peak) / FS
        rr_prev = (s - meta[i - 1][1]) / FS if i > 0 and meta[i - 1][0] == rec else np.nan
        rr_next = (meta[i + 1][1] - s) / FS if i + 1 < len(meta) and meta[i + 1][0] == rec else np.nan
        rows.append({"record": rec, "sample": s, "symbol": sym,
                     "true_class": CLASSES[y[k]], "predicted_class": CLASSES[pred[k]],
                     "confidence": round(float(conf[k]), 4),
                     "rr_prev_s": round(rr_prev, 3), "rr_next_s": round(rr_next, 3),
                     "r_amplitude": round(float(w[HALF]), 3), "peak_abs": round(float(peak), 3),
                     "qrs_width_ms": round(width_ms, 1), "energy": round(float(np.mean(w ** 2)), 4)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mitdb")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    args = ap.parse_args()
    tf.keras.utils.set_random_seed(42)

    train_recs = sorted(DS1)
    n_val = round(0.15 * len(train_recs))
    val_recs, train_recs = train_recs[:n_val], train_recs[n_val:]
    print("training records:", train_recs)
    print("validation records:", val_recs)
    print("test records (DS2):", DS2)
    Xtr, ytr, _ = load_split(args.data, train_recs)
    Xva, yva, _ = load_split(args.data, val_recs)
    Xte, yte, meta_te = load_split(args.data, DS2)
    print(f"beats: train {len(ytr)}, validation {len(yva)}, test {len(yte)}")
    Xtr, Xva, Xte = Xtr[..., None], Xva[..., None], Xte[..., None]

    model = build_model()
    model.summary()
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                         restore_best_weights=True)
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=args.epochs,
              batch_size=128, callbacks=[stop], verbose=2)
    model.save("ecg_cnn.keras")

    probs = model.predict(Xte, batch_size=512, verbose=0)
    pred = probs.argmax(1)
    report(yte, pred)

    # features of every test beat, extracted after prediction
    rows = extract_features(meta_te, yte, pred, probs.max(1), range(len(meta_te)))
    with open("features.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nfeatures for {len(rows)} test beats written to features.csv")


if __name__ == "__main__":
    main()
