# =============================================================================
# CLUSTER-BASED DUPLICATE GROUPING
#
# Purpose:
# Identify groups of potentially related ultrasound images using
# orientation-invariant difference-hash distances.
#
# Method:
# - Calculate pairwise Hamming distances across image orientations.
# - Apply hierarchical agglomerative clustering using average linkage.
# - Generate duplicate-group assignments at 40, 60 and 80-bit thresholds.
#
# Outputs:
# - Cluster sizes and mixed-label cluster statistics.
# - Train/test cluster overlap in the official dataset split.
# - Optional 16x16 thumbnail classification baseline using group-aware
#   cross-validation.
# - CSV file containing image identifiers and cluster assignments.
#
# Run after audit_calibration.py in the same session.
#
# Required variables:
# files, y, split_tag, md5, V, SEED
#
# Optional variable:
# G64 (enables the thumbnail classification baseline).
# =============================================================================
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
import cv2

NAME = "PCOSGen_PCO_visible"
CUTS = [40, 60, 80]
N = len(y)
ham = lambda A, B: A.sum(1)[:, None] + B.sum(1)[None, :] - 2 * (A @ B.T)
D = ham(V[0], V[0])
for k in range(1, 8): D = np.minimum(D, ham(V[0], V[k]))
D = np.minimum(D, D.T).astype(np.float64); np.fill_diagonal(D, 0)
Z = linkage(squareform(D, checks=False), method="average")
print(f"average-linkage clustering on {N} images done")

tiny = np.stack([cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA).ravel() / 255.0 for g in G64]) if "G64" in globals() else None
out = pd.DataFrame({"file": files, "label": y, "official_split": split_tag, "md5": md5})
tr, te = split_tag == "train", split_tag == "test"
for T in CUTS:
    gr = fcluster(Z, t=T, criterion="distance")
    out[f"grp{T}"] = gr
    sizes = np.bincount(gr)[1:]
    mixed = sum(len(set(y[gr == g])) > 1 for g in np.unique(gr) if (gr == g).sum() > 1)
    shared = len(set(gr[tr]) & set(gr[te]))
    te_leak = np.mean(np.isin(gr[te], np.unique(gr[tr])))
    print(f"\ncut {T} bits: {len(sizes)} clusters | largest {sizes.max()} ({100*sizes.max()/N:.1f}%) | singletons {(sizes==1).sum()} "
          f"| mixed-label clusters {mixed}")
    print(f"   official split: clusters spanning train AND test: {shared} | test images sharing a cluster with train: {100*te_leak:.1f}%")
    if tiny is not None:
        p = np.zeros(N)
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(tiny, y, gr):
            p[b] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1, class_weight="balanced")).fit(tiny[a], y[a]).predict_proba(tiny[b])[:, 1]
        print(f"   16x16 thumbnail LogReg baseline, group-aware 5-fold: bal.acc {100*balanced_accuracy_score(y,(p>=.5)):.1f} | AUC {roc_auc_score(y,p):.3f}")

out.to_csv(f"/kaggle/working/{NAME}_groups.csv", index=False)
print(f"\nSaved /kaggle/working/{NAME}_groups.csv  (columns: {list(out.columns)})")
print("\nReading guide:")
print("  Examine cluster sizes, mixed-label clusters and train/test overlap")
print("  at each distance threshold.")
print("  Use pair_check visual inspections to assess whether grouped images")
print("  represent the same scan or genuinely different scans.")
print("  Compare results across thresholds to assess sensitivity to the")
print("  duplicate-grouping definition.")
