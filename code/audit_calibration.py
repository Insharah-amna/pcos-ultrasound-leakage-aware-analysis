# =============================================================================
# AUDIT CALIBRATION CELL - run right after dataset_audit.py, SAME session
# (needs: files, y, md5, split_tag, SEED from the audit cell)
# Why: the audit's 9x8 hash comes from a 16x16 thumbnail - very coarse. Ultrasound
# images look alike, so its "near-duplicate" rates are UPPER BOUNDS. This cell:
#   C1 label conflicts among byte-identical files (hash-free, solid evidence)
#   C2 duplicate rates with a finer 256-bit hash (flip/rot90 invariant)
#   C3 official train->test leakage with the finer hash
#   C4 a PNG of random image pairs per distance bin, so YOU can judge by eye
#   C5 tiny-image shortcut test re-run under stricter/looser grouping
# =============================================================================
import numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
rng = np.random.default_rng(SEED)
N = len(files)

# ---- C1: exact duplicates with conflicting labels
d = pd.DataFrame({"md5": md5, "y": y}).groupby("md5")["y"].agg(["size", "nunique"])
dups = d[d["size"] > 1]
print(f"[C1] byte-identical groups: {len(dups)} | with CONFLICTING labels: {int((dups['nunique'] > 1).sum())}"
      f"  (these are unambiguous label-noise cases)")

# ---- C2: finer hash
G64 = np.stack([cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (64, 64), interpolation=cv2.INTER_AREA) for p in files])
def dh256(g):
    s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
    return (s[:, 1:] > s[:, :-1]).ravel().astype(np.float32)
V = []
for k in range(8):
    f = G64 if k < 4 else G64[:, :, ::-1]
    r = np.rot90(f, k % 4, axes=(1, 2))
    V.append(np.stack([dh256(np.ascontiguousarray(x)) for x in r]))
ham = lambda A, B: A.sum(1)[:, None] + B.sum(1)[None, :] - 2 * (A @ B.T)
D = ham(V[0], V[0])
for k in range(1, 8): D = np.minimum(D, ham(V[0], V[k]))
np.fill_diagonal(D, 999)
print("\n[C2] fine 256-bit hash (10 bits ~ 4% of bits differ):")
for T in [0, 5, 10, 20, 30, 40]:
    ng, gr = connected_components(csr_matrix(D <= T), directed=False)
    mixed = sum(len(set(y[gr == g])) > 1 for g in range(ng) if (gr == g).sum() > 1)
    print(f"   T<={T:<2}: {100*np.mean((D<=T).any(1)):5.1f}% images have a twin | groups {ng:5d} | largest {np.bincount(gr).max():5d} | mixed-label groups {mixed}")

# ---- C3: official split leakage with fine hash
if {"train", "test"} <= set(split_tag):
    tr, te = split_tag == "train", split_tag == "test"
    dm = D[np.ix_(te, tr)].min(1)
    print("\n[C3] test images with a twin in TRAIN (fine hash): " + " | ".join(f"T<={T}: {100*np.mean(dm<=T):.1f}%" for T in [0, 5, 10, 20, 30]))

# ---- C4: eyeball pairs
bins = [(0, 0), (1, 10), (11, 20), (21, 30), (31, 40)]
fig, ax = plt.subplots(len(bins), 4, figsize=(12, 2.4 * len(bins)))
big = lambda p: cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (128, 128))
for r, (lo, hi) in enumerate(bins):
    flat = np.flatnonzero(np.triu((D >= lo) & (D <= hi), 1))
    pick = rng.choice(flat, min(4, len(flat)), replace=False) if len(flat) else []
    for c in range(4):
        ax[r, c].axis("off")
        if c < len(pick):
            i, j = divmod(int(pick[c]), N)
            ax[r, c].imshow(np.hstack([big(files[i]), big(files[j])]), cmap="gray")
            ax[r, c].set_title(f"bits {lo}-{hi} | labels {y[i]},{y[j]}", fontsize=8)
plt.tight_layout(); plt.savefig("/kaggle/working/pair_check.png", dpi=110); plt.show()
print("[C4] Look at the pairs: from which distance bin do they stop being the same scan / same video frame?")

# ---- C5: tiny-image shortcut test under different groupings
tiny = np.stack([cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA).ravel() / 255.0 for g in G64])
def cv_pred(X, groups, make):
    p = np.zeros(N)
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups):
        p[b] = make().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    return p
lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1, class_weight="balanced"))
rf = lambda: RandomForestClassifier(300, random_state=SEED, n_jobs=-1, class_weight="balanced")
print("\n[C5] 16x16-pixel shortcut baseline under different duplicate groupings (chance: bal.acc 50, AUC 0.5):")
for T in [10, 30]:
    ng, gr = connected_components(csr_matrix(D <= T), directed=False)
    for nm, mk in [("LogReg", lr), ("RF", rf)]:
        p = cv_pred(tiny, gr, mk)
        print(f"   group T<={T:<2} (largest {np.bincount(gr).max():4d}) {nm:6s} bal.acc {100*balanced_accuracy_score(y,(p>=.5)):5.1f} | AUC {roc_auc_score(y,p):.3f}")
del D
