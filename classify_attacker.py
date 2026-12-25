# -*- coding: utf-8 -*-
"""
Edge Shield - Attacker classifier (uses the TRAINED model)
==========================================================
Loads attacker_model.joblib (trained once by attacker_clustering.py) and
labels a honeypot session with its attacker archetype — WITHOUT re-clustering.

This is how the ML plugs into the rest of the system: the live dashboard /
MQTT pipeline can call classify_session() to tag each incoming session.

Example:
    from classify_attacker import load_model, classify_session
    model = load_model()
    label, desc = classify_session(model, {
        "login_attempts": 1, "distinct_pw": 1, "login_success": 1,
        "commands": 12, "downloaded": 1, "duration_s": 25, "service": "Telnet",
    })
    # -> ("Malware droppers", "...")
"""

import os
import numpy as np

BU = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BU, "attacker_model.joblib")


def load_model(path=MODEL_PATH):
    import joblib
    return joblib.load(path)


def _feature_row(model, s):
    """Build the model's feature vector from a session dict."""
    commands = float(s.get("commands", 0))
    duration = float(s.get("duration_s", 0))
    row = {
        "login_attempts": float(s.get("login_attempts", 0)),
        "distinct_pw": float(s.get("distinct_pw", 0)),
        "login_success": float(s.get("login_success", 0)),
        "log_commands": np.log1p(commands),
        "downloaded": float(s.get("downloaded", 0)),
        "log_duration": np.log1p(duration),
        "is_telnet": 1.0 if str(s.get("service", "")).lower() == "telnet" else 0.0,
    }
    return np.array([[row[f] for f in model["features"]]])


def classify_session(model, session):
    """Return (archetype_name, description) for one session dict."""
    X = model["scaler"].transform(_feature_row(model, session))
    cluster = int(model["kmeans"].predict(X)[0])
    name, desc = model["cluster_names"].get(cluster, ("Unknown", ""))
    return name, desc


if __name__ == "__main__":
    # quick self-test with a few made-up sessions
    m = load_model()
    print(f"Model trained on {m['trained_on_sessions']} sessions, "
          f"sklearn {m['sklearn_version']}")
    tests = [
        {"login_attempts": 1, "distinct_pw": 1, "login_success": 0,
         "commands": 0, "downloaded": 0, "duration_s": 0.9, "service": "Telnet"},
        {"login_attempts": 1, "distinct_pw": 1, "login_success": 1,
         "commands": 15, "downloaded": 1, "duration_s": 29, "service": "Telnet"},
        {"login_attempts": 0, "distinct_pw": 0, "login_success": 0,
         "commands": 0, "downloaded": 0, "duration_s": 12, "service": "SSH"},
        {"login_attempts": 4, "distinct_pw": 4, "login_success": 0,
         "commands": 0, "downloaded": 0, "duration_s": 21, "service": "SSH"},
    ]
    for t in tests:
        name, _ = classify_session(m, t)
        print(f"  {t['service']:6} att={t['login_attempts']} cmd={t['commands']:>3} "
              f"dl={t['downloaded']} -> {name}")
