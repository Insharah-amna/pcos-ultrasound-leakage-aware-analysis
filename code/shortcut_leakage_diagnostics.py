# =============================================================================
# Diagnostics cell - run AFTER the reproduction cell, in the SAME session
# (needs: paths, labels, H, FUSED, FEATS, SPLITS, groups, SEED, HASH_T, hamming)
# Question: why is a leakage-"safe" split still ~99.6% and LogReg 100%?
#   T1 metadata-only baseline      (file size / width / height / format)
#   T2 tiny-image baseline         (16x16 grayscale + histogram, no deep features)
#   T3 orientation-invariant regrouping (catches flipped/rotated copies dHash misses)
#   T4 feature-space nearest-neighbour check on the group-aware split
# =============================================================================
import os, numpy as np, cv2
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

idx = np.arange(len(labels))
trB, vaB, teB = SPLITS["B_group_aware(leakage-safe)"]

def report(tag, y, pred, score=None):
    auc = f" | AUC {roc_auc_score(y, score):.4f}" if score is not None else ""
    print(f"  {tag:46s} acc {accuracy_score(y, pred)*100:6.2f}{auc}")

# ---------------- T1: metadata only ----------------
meta = []
for p in paths:
    with Image.open(p) as im: w, h = im.size; fmt = im.format; mode = im.mode
    meta.append([w, h, os.path.getsize(p), w / h, int(fmt == "JPEG"), int(mode == "RGB"), os.path.getsize(p) / (w * h)])
meta = np.array(meta, dtype=float)
print("\n[T1] image sizes per class (top 5 most common WxH):")
for c in (0, 1):
    u, n = np.unique(meta[labels == c][:, :2], axis=0, return_counts=True)
    top = np.argsort(-n)[:5]
    print(f"  class {c}: {len(u)} distinct sizes; top:", [(tuple(map(int, u[i])), int(n[i])) for i in top])
rf = RandomForestClassifier(300, random_state=SEED, n_jobs=-1).fit(meta[trB], labels[trB])
report("T1 RandomForest on METADATA only (split B)", labels[teB], rf.predict(meta[teB]), rf.predict_proba(meta[teB])[:, 1])

# ---------------- T2: tiny-image baseline ----------------
tiny = np.zeros((len(paths), 16 * 16), np.float32); hist = np.zeros((len(paths), 32), np.float32); G16 = np.zeros((len(paths), 16, 16), np.uint8)
for i, p in enumerate(paths):
    g = cv2.imread(p, cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if g is None: g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    G16[i] = cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA)
    tiny[i] = G16[i].flatten() / 255.0
    hist[i] = np.histogram(g, bins=32, range=(0, 255))[0] / g.size
T2 = np.hstack([tiny, hist])
sc = StandardScaler().fit(T2[trB]); lr = LogisticRegression(max_iter=1000, C=0.1).fit(sc.transform(T2[trB]), labels[trB])
report("T2 LogReg on 16x16 pixels+histogram (split B)", labels[teB], lr.predict(sc.transform(T2[teB])), lr.predict_proba(sc.transform(T2[teB]))[:, 1])
rf2 = RandomForestClassifier(300, random_state=SEED, n_jobs=-1).fit(T2[trB], labels[trB])
report("T2 RandomForest on 16x16 pixels+histogram", labels[teB], rf2.predict(T2[teB]), rf2.predict_proba(T2[teB])[:, 1])

# ---------------- T3: orientation-invariant regrouping ----------------
def dh(g16):
    g = cv2.resize(g16, (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten().astype(np.float32)
def dihedral(g):
    out = []
    for f in (g, np.fliplr(g)):
        for k in range(4): out.append(np.rot90(f, k))
    return out
H0 = np.stack([dh(g) for g in G16])
Dmin = hamming(H0, H0)
for k in range(1, 8):
    Hk = np.stack([dh(np.ascontiguousarray(dihedral(g)[k])) for g in G16])
    Dmin = np.minimum(Dmin, hamming(H0, Hk))
np.fill_diagonal(Dmin, 99)
print(f"\n[T3] images with an orientation-invariant near-dup (<= {HASH_T} bits): {100*np.mean((Dmin<=HASH_T).any(1)):.1f}%")
ng2, groups2 = connected_components(csr_matrix(Dmin <= HASH_T), directed=False)
print(f"     groups: {ng2} (was {len(set(groups))}) | largest: {np.bincount(groups2).max()}")
del Dmin
folds = list(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED).split(idx, labels, groups2))
te2, va2 = folds[0][1], folds[1][1]; tr2 = np.setdiff1d(idx, np.concatenate([te2, va2]))
sc = StandardScaler().fit(FUSED[tr2]); clf = LogisticRegression(max_iter=500, C=0.1).fit(sc.transform(FUSED[tr2]), labels[tr2])
report("T3 LogReg on fused deep feats, regrouped split", labels[te2], clf.predict(sc.transform(FUSED[te2])), clf.predict_proba(sc.transform(FUSED[te2]))[:, 1])
print(f"     test PCOS% = {100*labels[te2].mean():.1f} | test size = {len(te2)}")

# ---------------- T4: feature-space neighbours on split B ----------------
F = FUSED / (np.linalg.norm(FUSED, axis=1, keepdims=True) + 1e-9)
S = F[teB] @ F[trB].T
nn = S.argmax(1); smax = S.max(1)
print(f"\n[T4] split B: median cosine to nearest TRAIN image = {np.median(smax):.3f} | "
      f"share > 0.95: {100*np.mean(smax>0.95):.1f}% | 1-NN accuracy: {100*np.mean(labels[trB][nn]==labels[teB]):.2f}%")
print("\nReading guide:")
print("  High T1: metadata carries substantial label information.")
print("  High T2: low-resolution image information is predictive;")
print("           this may include both anatomical and acquisition cues.")
print("  T3 performance drop: results are sensitive to stricter")
print("           orientation-invariant duplicate grouping.")
print("  T4: high feature similarity and 1-NN accuracy indicate")
print("      similar training counterparts; inspect these pairs.")
