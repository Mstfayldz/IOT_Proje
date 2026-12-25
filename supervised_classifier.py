# -*- coding: utf-8 -*-
"""
Edge Shield - Supervised Attacker Classifier
============================================
IoT course project. SUPERVISED model that PREDICTS a session's attacker type.

Idea (cluster-then-classify):
  The unsupervised K-means model already discovered 6 attacker archetypes and
  assigned every one of the 70,169 sessions to one of them. We take those
  cluster assignments as LABELS (ground truth) and train a supervised classifier
  (Random Forest) that learns to predict the archetype of a NEW session directly
  from its 7 behavioural features.

Why this is useful:
  - Gives a deployable predictor: a new session -> predicted archetype, instantly.
  - Gives standard supervised metrics the jury asked about: accuracy, F1,
    confusion matrix, per-class precision/recall.
  - Gives feature importance: which behaviours matter most for each type.
  - A Decision Tree variant prints human-readable IF/THEN rules.

Honest note: labels come from K-means, which used the same features, so accuracy
is expected to be high — the classifier is learning the clustering's decision
boundary. That is the point of cluster-then-classify: a fast, interpretable,
measurable model that reproduces and generalises the discovered structure.

Run (next to attacker_clustering.py + attacker_model.joblib + the cowrie data):
    python supervised_classifier.py data/honeypot
    python supervised_classifier.py /path/to/cowrie.json.2026-10-26
Outputs (next to this script):
    supervised_model.joblib          the trained classifier
    supervised_report.txt            metrics + confusion matrix + rules
    confusion_matrix.png             confusion matrix figure
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix)

# reuse the exact feature pipeline from the clustering script
from attacker_clustering import find_files, extract_sessions, FEATURES

BU = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BU, "attacker_model.joblib")


def build_dataset(path):
    """Read cowrie data -> per-session features (X) + archetype labels (y).
    Labels come from the already-trained K-means model (consistent with the
    dashboard)."""
    files = find_files(path)
    if not files:
        print(f"No cowrie files under {path}")
        sys.exit(1)
    print(f"Reading {len(files)} file(s)...")
    df = extract_sessions(files)
    print(f"Sessions: {len(df)}")

    # same feature engineering as training
    df["log_commands"] = np.log1p(df["commands"])
    df["log_duration"] = np.log1p(df["duration_s"])
    df["is_telnet"] = (df["service"] == "Telnet").astype(int)

    if not os.path.isfile(MODEL_PATH):
        print(f"!! {MODEL_PATH} not found. Run attacker_clustering.py first.")
        sys.exit(1)
    model = joblib.load(MODEL_PATH)

    # labels = the cluster each session belongs to, named via the model
    Xs = model["scaler"].transform(df[FEATURES].values)
    clusters = model["kmeans"].predict(Xs)
    names = {c: nm for c, (nm, _d) in model["cluster_names"].items()}
    df["archetype"] = [names.get(int(c), f"cluster {c}") for c in clusters]

    X = df[FEATURES].copy()      # Random Forest is scale-invariant -> raw features
    y = df["archetype"].copy()
    return X, y


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BU, "data", "honeypot")
    X, y = build_dataset(path)

    print("\nClass distribution (archetype counts):")
    print(y.value_counts().to_string())

    min_class = int(y.value_counts().min())

    # ---- train / test split (stratified when every class has >=2 members) ----
    strat = y if min_class >= 2 else None
    if strat is None:
        print("\n(Note: a class has <2 members — small sample, using a plain "
              "split without stratification. On the full dataset this won't happen.)")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=strat)

    # ---- Random Forest (main model) ------------------------------------------
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    pred = rf.predict(X_te)

    acc = accuracy_score(y_te, pred)
    f1m = f1_score(y_te, pred, average="macro")
    f1w = f1_score(y_te, pred, average="weighted")

    # cross-validation for a robust accuracy estimate (folds <= smallest class)
    n_folds = min(5, min_class)
    if n_folds >= 2:
        cv = cross_val_score(rf, X, y,
                             cv=StratifiedKFold(n_folds, shuffle=True, random_state=42),
                             scoring="accuracy", n_jobs=-1)
    else:
        cv = np.array([acc])  # too few samples for CV (small sample only)

    labels_sorted = sorted(y.unique())
    cm = confusion_matrix(y_te, pred, labels=labels_sorted)
    report = classification_report(y_te, pred, digits=3, zero_division=0)

    # feature importances
    imp = sorted(zip(FEATURES, rf.feature_importances_), key=lambda t: -t[1])

    # ---- Decision Tree (for readable IF/THEN rules) --------------------------
    dt = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_tr, y_tr)
    dt_acc = accuracy_score(y_te, dt.predict(X_te))
    rules = export_text(dt, feature_names=list(FEATURES))

    # ---- print + save --------------------------------------------------------
    lines = []
    def out(s=""):
        print(s); lines.append(s)

    out("=" * 60)
    out("SUPERVISED ATTACKER CLASSIFIER — RESULTS")
    out("=" * 60)
    out(f"Sessions: {len(X)}   Train: {len(X_tr)}   Test: {len(X_te)}")
    out(f"Classes : {len(labels_sorted)}  -> {labels_sorted}")
    out("")
    out("Random Forest:")
    out(f"  Accuracy (test)      : {acc:.4f}")
    out(f"  Macro F1 (test)      : {f1m:.4f}")
    out(f"  Weighted F1 (test)   : {f1w:.4f}")
    out(f"  {n_folds}-fold CV accuracy   : {cv.mean():.4f} +/- {cv.std():.4f}")
    out(f"Decision Tree accuracy : {dt_acc:.4f}  (depth 4, for readable rules)")
    out("")
    out("Per-class report (precision / recall / F1):")
    out(report)
    out("Confusion matrix (rows = true, cols = predicted):")
    out("labels: " + " | ".join(labels_sorted))
    out(str(cm))
    out("")
    out("Feature importance (Random Forest):")
    for name, v in imp:
        out(f"  {name:<14} {v:.3f}")
    out("")
    out("Decision Tree rules (depth 4 — human-readable):")
    out(rules)

    with open(os.path.join(BU, "supervised_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    joblib.dump({"model": rf, "features": list(FEATURES),
                 "classes": labels_sorted},
                os.path.join(BU, "supervised_model.joblib"))

    # confusion matrix figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels_sorted)))
        ax.set_yticks(range(len(labels_sorted)))
        ax.set_xticklabels(labels_sorted, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels_sorted, fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title("Confusion matrix — supervised attacker classifier")
        for i in range(len(labels_sorted)):
            for j in range(len(labels_sorted)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=8)
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig(os.path.join(BU, "confusion_matrix.png"), dpi=130)
        out("\nSaved: confusion_matrix.png")
    except Exception as e:
        out(f"\n(Confusion-matrix figure skipped: {e})")

    print("\nSaved: supervised_model.joblib, supervised_report.txt")


if __name__ == "__main__":
    main()
