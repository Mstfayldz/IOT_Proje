# -*- coding: utf-8 -*-
"""
Edge Shield - Attacker Behaviour Clustering (unsupervised ML)
============================================================
IoT course project. UNSUPERVISED clustering of honeypot sessions into
attacker archetypes. Deliberately different from the graduation project's
SUPERVISED classification (brute_force vs scan): here we use NO labels and
let the data reveal natural attacker types.

Pipeline:
  1. Read cowrie.json, aggregate events into per-session behaviour features.
  2. Scale features, run KMeans, pick k by silhouette.
  3. Auto-name each cluster from its behavioural profile (archetype).
  4. Write attacker_profiles.json for the dashboard to display.

Run:
    python attacker_clustering.py data/honeypot
    python attacker_clustering.py /path/to/cowrie.json
Outputs: attacker_profiles.json (next to this script)

Offline analysis — needs no Pi, VPS or MQTT.
"""

import glob
import json
import os
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BU = os.path.dirname(os.path.abspath(__file__))
FEATURES = ["login_attempts", "distinct_pw", "login_success",
            "log_commands", "downloaded", "log_duration", "is_telnet"]


def find_files(path):
    if os.path.isfile(path):
        return [path]
    out = []
    for pat in ("cowrie.json*", "cowrie_json*"):
        out += glob.glob(os.path.join(path, "**", pat), recursive=True)
    return sorted(set(out))


def _ts(t):
    try:
        return datetime.fromisoformat(t.replace("Z", "+00:00"))
    except Exception:
        return None


def extract_sessions(files):
    S = defaultdict(lambda: {
        "src_ip": None, "dst_port": None, "login_fail": 0, "login_ok": 0,
        "passwords": set(), "usernames": set(), "commands": 0, "download": 0,
        "first": None, "last": None})
    for fn in files:
        with open(fn, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = o.get("session")
                if not sid:
                    continue
                s = S[sid]
                if s["src_ip"] is None:
                    s["src_ip"] = o.get("src_ip")
                if o.get("dst_port") is not None:
                    s["dst_port"] = o.get("dst_port")
                e = o.get("eventid", "")
                t = _ts(o.get("timestamp", ""))
                if t:
                    if s["first"] is None or t < s["first"]:
                        s["first"] = t
                    if s["last"] is None or t > s["last"]:
                        s["last"] = t
                if e == "cowrie.login.failed":
                    s["login_fail"] += 1
                    s["passwords"].add(str(o.get("password")))
                    s["usernames"].add(str(o.get("username")))
                elif e == "cowrie.login.success":
                    s["login_ok"] += 1
                    s["passwords"].add(str(o.get("password")))
                    s["usernames"].add(str(o.get("username")))
                elif e == "cowrie.command.input":
                    s["commands"] += 1
                elif e in ("cowrie.session.file_download",
                           "cowrie.session.file_download.failed",
                           "cowrie.session.file_upload"):
                    s["download"] += 1
    rows = []
    for sid, s in S.items():
        svc = "SSH" if s["dst_port"] in (22, 2222) else (
              "Telnet" if s["dst_port"] in (23, 2223) else "Other")
        dur = (s["last"] - s["first"]).total_seconds() if (s["first"] and s["last"]) else 0.0
        rows.append({
            "session": sid, "src_ip": s["src_ip"], "service": svc,
            "login_attempts": s["login_fail"] + s["login_ok"],
            "distinct_pw": len(s["passwords"] - {"None"}),
            "login_success": 1 if s["login_ok"] > 0 else 0,
            "commands": s["commands"],
            "downloaded": 1 if s["download"] > 0 else 0,
            "duration_s": round(dur, 1),
        })
    return pd.DataFrame(rows)


def pick_k(X, kmin=2, kmax=6):
    rng = np.random.RandomState(42)
    idx = rng.choice(len(X), size=min(8000, len(X)), replace=False)
    best_k, best_s, scores = kmin, -1, {}
    for k in range(kmin, kmax + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        s = silhouette_score(X[idx], km.labels_[idx])
        scores[k] = round(float(s), 3)
        if s > best_s:
            best_s, best_k = s, k
    return best_k, scores


def name_archetype(p):
    """Map a cluster's behavioural profile to a human archetype."""
    if p["downloaded"] > 0.5:
        return ("Malware droppers",
                "Log in, run commands and pull a botnet binary — the real threat.")
    if p["login_attempts"] < 0.5:
        return ("Pure scanners / probers",
                "Connect and leave without trying any credentials — reconnaissance.")
    if p["distinct_pw"] > 2:
        return ("Persistent brute-forcers",
                "Try several different credentials in one session.")
    if p["login_success"] > 0.5 and p["commands"] > 2:
        return ("Post-login command runners",
                "Break in and run commands, but do not fetch a payload.")
    if p["is_telnet"] > 0.5:
        return ("Telnet credential-spray bots",
                "One credential on Telnet, then move on — Mirai-style mass bots.")
    return ("SSH credential-spray bots",
            "One credential on SSH, then move on — automated mass scanning.")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BU, "data", "honeypot")
    files = find_files(path)
    if not files:
        print(f"No cowrie files under {path}")
        sys.exit(1)
    print(f"Reading {len(files)} file(s)...")
    df = extract_sessions(files)
    print(f"Sessions: {len(df)}")

    df["log_commands"] = np.log1p(df["commands"])
    df["log_duration"] = np.log1p(df["duration_s"])
    df["is_telnet"] = (df["service"] == "Telnet").astype(int)
    scaler = StandardScaler().fit(df[FEATURES].values)
    X = scaler.transform(df[FEATURES].values)

    k, scores = pick_k(X)
    print(f"Silhouette by k: {scores}  -> k={k}")
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    df["cluster"] = km.labels_

    profiles = []
    for c in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == c]
        p = {
            "login_attempts": float(sub["login_attempts"].mean()),
            "distinct_pw": float(sub["distinct_pw"].mean()),
            "login_success": float(sub["login_success"].mean()),
            "commands": float(sub["commands"].mean()),
            "downloaded": float(sub["downloaded"].mean()),
            "duration_s": float(sub["duration_s"].mean()),
            "is_telnet": float(sub["is_telnet"].mean()),
        }
        name, desc = name_archetype(p)
        top_ips = sub["src_ip"].value_counts().head(5)
        profiles.append({
            "name": name, "description": desc,
            "count": int(len(sub)),
            "pct": round(len(sub) / len(df) * 100, 1),
            "metrics": {
                "avg_login_attempts": round(p["login_attempts"], 2),
                "avg_distinct_passwords": round(p["distinct_pw"], 2),
                "login_success_rate": round(p["login_success"], 2),
                "avg_commands": round(p["commands"], 2),
                "malware_download_rate": round(p["downloaded"], 2),
                "avg_duration_s": round(p["duration_s"], 1),
                "telnet_share": round(p["is_telnet"], 2),
            },
            "top_ips": [{"ip": ip, "sessions": int(n)} for ip, n in top_ips.items()],
        })

    # Merge clusters that got the same archetype name (KMeans may split a type)
    merged = {}
    for pr in profiles:
        key = pr["name"]
        if key not in merged:
            merged[key] = pr
        else:
            m = merged[key]
            tot = m["count"] + pr["count"]
            for mk in m["metrics"]:
                m["metrics"][mk] = round(
                    (m["metrics"][mk] * m["count"] + pr["metrics"][mk] * pr["count"]) / tot, 2)
            m["count"] = tot
            m["pct"] = round(m["pct"] + pr["pct"], 1)
    profiles = sorted(merged.values(), key=lambda x: -x["count"])

    out = {
        "generated": datetime.now().isoformat(),
        "total_sessions": int(len(df)),
        "k": int(k),
        "silhouette_by_k": scores,
        "features_used": FEATURES,
        "archetypes": profiles,
    }
    dest = os.path.join(BU, "attacker_profiles.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nWrote {dest}")

    # --- Save the TRAINED model so it is portable across machines ---
    # Bundle: scaler + kmeans + cluster-id -> (name, description) mapping.
    try:
        import joblib
        import sklearn
        cluster_names = {}
        for c in sorted(df["cluster"].unique()):
            sub = df[df["cluster"] == c]
            pr = {k: float(sub[k].mean()) for k in
                  ["login_attempts", "distinct_pw", "login_success",
                   "commands", "downloaded", "duration_s", "is_telnet"]}
            cluster_names[int(c)] = name_archetype(pr)
        model = {
            "scaler": scaler,
            "kmeans": km,
            "features": FEATURES,
            "cluster_names": cluster_names,
            "sklearn_version": sklearn.__version__,
            "trained_on_sessions": int(len(df)),
        }
        mpath = os.path.join(BU, "attacker_model.joblib")
        joblib.dump(model, mpath)
        print(f"Wrote trained model: {mpath}  (sklearn {sklearn.__version__})")
    except Exception as e:
        print(f"(model not saved: {e})")
    print("\n=== ARCHETYPES ===")
    for pr in profiles:
        print(f"  {pr['pct']:>5}%  {pr['name']:<30} (n={pr['count']})")


if __name__ == "__main__":
    main()
