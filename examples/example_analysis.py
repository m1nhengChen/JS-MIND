#!/usr/bin/env python3
"""
Example analysis of JS-MIND networks.

Usage:
    python example_analysis.py --net-dir /path/to/output_dir --labels labels.csv

--net-dir   folder with the per-subject matrices ({subject}.txt) from network_construction/
--labels    CSV with two columns: subject_id, label (e.g. CN / AD / LBD)

For every pair of groups it reports the cross-validated AUC of a logistic regression
on the network edges, and compares two graph metrics between the groups.
"""

import argparse
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_networks(net_dir, labels_csv):
    labels = pd.read_csv(labels_csv, dtype=str).set_index("subject_id")["label"]
    mats, groups = [], []
    for sid, group in labels.items():
        path = Path(net_dir) / f"{sid}.txt"
        if path.exists():
            mats.append(np.loadtxt(path))
            groups.append(group)
    return np.array(mats), np.array(groups)


def edges(mat):
    """Upper-triangle edge weights as a feature vector."""
    return mat[np.triu_indices_from(mat, k=1)]


def graph_metrics(mat, density=0.2):
    """Keep the strongest edges at the given density, then compute global metrics."""
    w = edges(mat)
    thr = np.sort(w)[-int(round(density * len(w)))]
    adj = (mat >= thr).astype(int)
    np.fill_diagonal(adj, 0)
    g = nx.from_numpy_array(adj)
    return {
        "global_efficiency": nx.global_efficiency(g),
        "clustering": nx.average_clustering(g),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net-dir", required=True)
    ap.add_argument("--labels", required=True)
    args = ap.parse_args()

    mats, groups = load_networks(args.net_dir, args.labels)
    print(f"Loaded {len(mats)} subjects: {pd.Series(groups).value_counts().to_dict()}")

    X = np.array([edges(m) for m in mats])
    metrics = pd.DataFrame([graph_metrics(m) for m in mats])

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for a, b in combinations(sorted(set(groups)), 2):
        mask = np.isin(groups, [a, b])
        y = (groups[mask] == b).astype(int)

        auc = cross_val_score(clf, X[mask], y, cv=cv, scoring="roc_auc")
        print(f"\n{a} vs {b}: AUC = {auc.mean():.3f} ± {auc.std():.3f}")

        for name in metrics.columns:
            va, vb = metrics.loc[groups == a, name], metrics.loc[groups == b, name]
            t, p = ttest_ind(va, vb)
            print(f"  {name}: {a} {va.mean():.3f}, {b} {vb.mean():.3f} (t = {t:.2f}, p = {p:.3g})")


if __name__ == "__main__":
    main()
