# -*- coding: utf-8 -*-
"""
Edge Shield - Silhouette for k = 2..8 (to prove k=6 is the peak)
================================================================
Reuses the EXACT pipeline from attacker_clustering.py (same features,
same log1p + StandardScaler, same silhouette sampling). Scans k = 2..8.

HOW TO RUN (easiest): just press Run / F5 in your editor, but FIRST set
DATA_PATH below to the folder (or file) with your cowrie logs -- the SAME
data you used to train attacker_clustering.py.
"""
import os, sys
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from attacker_clustering import find_files, extract_sessions, FEATURES

# ===========================================================================
# >>> FILL THIS IN <<<  Put the path to your cowrie logs between the quotes.
# Use the r"..." form (raw string) so Windows backslashes work.
# Examples:
#   DATA_PATH = r"C:\Users\EXCALİBUR\Desktop\ml_egitim\data\honeypot"
#   DATA_PATH = r"C:\Users\EXCALİBUR\Desktop\ml_egitim\cowrie.json.2026-10-25"
# It can be a FOLDER (reads every cowrie.json* / cowrie_json* inside) or a single FILE.
DATA_PATH = r"C:\Users\EXCALİBUR\Desktop\ml_egitim\data\honeypot"
# ===========================================================================


def main():
    # command-line arg wins; otherwise use DATA_PATH set above
    path = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
    if not path:
        print("!! DATA_PATH is empty. Open this file and set DATA_PATH at the top")
        print("   to the folder/file with your cowrie logs, then run again.")
        sys.exit(1)
    if not os.path.exists(path):
        print(f"!! Path does not exist: {path}")
        print("   Check the DATA_PATH you typed at the top of this file.")
        sys.exit(1)

    files = find_files(path)
    if not files:
        print(f"!! No cowrie files found under: {path}")
        print("   Expected files named like cowrie.json* or cowrie_json*.")
        print("   Point DATA_PATH straight at that folder (or at one such file).")
        sys.exit(1)

    print(f"Reading {len(files)} file(s)...")
    df = extract_sessions(files)
    print(f"Sessions: {len(df)}")

    df["log_commands"] = np.log1p(df["commands"])
    df["log_duration"] = np.log1p(df["duration_s"])
    df["is_telnet"] = (df["service"] == "Telnet").astype(int)
    X = StandardScaler().fit_transform(df[FEATURES].values)

    rng = np.random.RandomState(42)
    idx = rng.choice(len(X), size=min(8000, len(X)), replace=False)

    print("\n k :  silhouette")
    print(" ---------------")
    best_k, best_s = 2, -1
    for k in range(2, 9):                       # 2..8
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        s = silhouette_score(X[idx], km.labels_[idx])
        if s > best_s:
            best_s, best_k = s, k
        print(f"  {k} :  {s:.3f}")
    print(f"\n-> highest silhouette at k={best_k} ({best_s:.3f})")
    if best_k != 6:
        print("WARNING: peak is NOT k=6. Do not claim k=6 is the max; "
              "tell Claude so we adjust the slide honestly.")


if __name__ == "__main__":
    main()