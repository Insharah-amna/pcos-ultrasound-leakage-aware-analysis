# =============================================================================
# CROSS-DATASET ANALYSIS: OVERLAP-REMOVED TRANSFER
#
# C1: Assess label agreement between cross-dataset near-duplicate images.
# C2: Evaluate transfer AUC on test images without a detected twin in the
#     training dataset.
# C3: Visualise cross-dataset nearest-neighbour pairs for manual inspection.
#
# Requires:
#   - figshare_effnet_<n>.npz
#   - pcosgen_effnet_only_<n>.npz or pcosgen_feats_<n>.npz
#   - PCOSGen duplicate-groups CSV
#   - Original PCOSGen and Figshare image files
#   - Feature caches and images accessible from the configured directories
# =============================================================================
import os, glob, warnings
from pathlib import Path
import numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")

FIGSHARE_DIR = "/kaggle/input/datasets/momochan1/pcos-figshare-dataset/PCOS_figshare"
OUT_DIR, SEED = "/kaggle/working", 42
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
find = lambda pat: glob.glob(f"{OUT_DIR}/{pat}") + glob.glob(f"/kaggle/input/**/{pat}", recursive=True)

# ---------------- PCOSGen
gcsv = find("PCOSGen_PCO_visible_groups.csv")[0]
dp = pd.read_csv(gcsv); p_files, p_y, p_grp = dp["file"].tolist(), dp["label"].values.astype(int), dp["grp60"].values
pe, pf = find(f"pcosgen_effnet_only_{len(p_y)}.npz"), find(f"pcosgen_feats_{len(p_y)}.npz")
Xp = np.load(pe[0])["X"] if pe else np.load(pf[0], allow_pickle=True)["EfficientNetV2B3"]

# ---------------- Figshare
def fig_label(path):
    s = os.path.basename(os.path.dirname(path)).lower().replace(" ", "").replace("-", "").replace("_", "")
    if any(k in s for k in ["noninfect", "notinfect", "nonpcos", "notpcos", "normal", "healthy"]): return 0
    if any(k in s for k in ["infect", "pcos"]): return 1
    return None
f_files = sorted(str(p) for p in Path(FIGSHARE_DIR).rglob("*") if p.suffix.lower() in EXT)
lab = [fig_label(p) for p in f_files]; keep = [i for i, v in enumerate(lab) if v is not None]
f_files = [f_files[i] for i in keep]; f_y = np.array([lab[i] for i in keep]).astype(int)
zf = np.load(find(f"figshare_effnet_{len(f_files)}.npz")[0]); Xf, Gf = zf["X"], zf["G"]
assert len(Xf) == len(f_y), "Figshare cache does not match the image list"
print(f"PCOSGen {len(p_y)} imgs | Figshare {len(f_y)} imgs")

# ---------------- fine-hash distance Figshare x PCOSGen (flip/rot90 invariant)
def dh256(g):
    s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA); return (s[:, 1:] > s[:, :-1]).ravel().astype(np.float32)
Gp = np.stack([cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA) for p in p_files])
Hf = np.stack([dh256(g) for g in Gf]); ham = lambda A, B: A.sum(1)[:, None] + B.sum(1)[None, :] - 2 * (A @ B.T)
D = None
for k in range(8):
    f = Gp if k < 4 else Gp[:, :, ::-1]; Hp = np.stack([dh256(np.ascontiguousarray(x)) for x in np.rot90(f, k % 4, axes=(1, 2))])
    Dk = ham(Hf, Hp); D = Dk if D is None else np.minimum(D, Dk)
dmin_f, nn_f, dmin_p, nn_p = D.min(1), D.argmin(1), D.min(0), D.argmin(0); del D

# ---------------- C1: label agreement on twins
print("\n[C1] Do twin images carry the same label in both datasets?  (Figshare 'infected' vs PCOSGen 'polycystic visible')")
for T in [0, 10]:
    sel = dmin_f <= T
    ct = pd.crosstab(pd.Series(f_y[sel], name="Figshare label"), pd.Series(p_y[nn_f[sel]], name="PCOSGen label"))
    print(f"  Figshare images with a PCOSGen twin at <= {T} bits: {sel.sum()}  | agreement {100*np.mean(f_y[sel]==p_y[nn_f[sel]]):.1f}%\n{ct.to_string()}")

# ---------------- C2: transfer on overlap-removed test sets
def auc_ci(yy, p, groups=None, B=300):
    rng = np.random.default_rng(SEED); s = []
    ug = np.unique(groups) if groups is not None else None
    ix = {g: np.where(groups == g)[0] for g in ug} if groups is not None else None
    for _ in range(B):
        ii = np.concatenate([ix[g] for g in rng.choice(ug, len(ug))]) if groups is not None else rng.integers(0, len(yy), len(yy))
        if len(set(yy[ii])) > 1: s.append(roc_auc_score(yy[ii], p[ii]))
    return np.percentile(s, [2.5, 97.5])
fit = lambda Xa, ya, Xb: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.01, class_weight="balanced")).fit(Xa, ya).predict_proba(Xb)[:, 1]
pX1, pX2 = fit(Xp, p_y, Xf), fit(Xf, f_y, Xp)          # trained once on the FULL training dataset
print("\n[C2] Transfer AUC on test images that have NO twin in the training dataset (distance > T bits)")
print("     (CIs for Figshare are too narrow: Figshare near-duplicates are not grouped. PCOSGen CIs resample duplicate clusters.)")
for T in [0, 10, 40, 80]:
    for nm, keepm, yy, pp, gg in [("X1 train PCOSGen -> test Figshare", dmin_f > T, f_y, pX1, None), ("X2 train Figshare -> test PCOSGen", dmin_p > T, p_y, pX2, p_grp)]:
        n = keepm.sum()
        if n < 150 or len(set(yy[keepm])) < 2: print(f"   T>{T:<2} {nm:36s} only {n} images left - skipped"); continue
        lo, hi = auc_ci(yy[keepm], pp[keepm], None if gg is None else gg[keepm])
        print(f"   T>{T:<2} {nm:36s} n={n:5d} (pos {100*yy[keepm].mean():4.1f}%) | AUC {roc_auc_score(yy[keepm], pp[keepm]):.3f} [{lo:.3f},{hi:.3f}] | PR-AUC {average_precision_score(yy[keepm], pp[keepm]):.3f}")
print("     chance AUC = 0.5. Compare with the all-images numbers from the previous cell (0.757 and 0.845).")

# ---------------- C3: eyeball twins
rng = np.random.default_rng(SEED); big = lambda p: cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (128, 128))
bins = [(0, 0), (1, 20), (21, 40)]
fig, ax = plt.subplots(len(bins), 4, figsize=(12, 2.4 * len(bins)))
for r, (lo, hi) in enumerate(bins):
    cand = np.where((dmin_f >= lo) & (dmin_f <= hi))[0]; pick = rng.choice(cand, min(4, len(cand)), replace=False) if len(cand) else []
    for c in range(4):
        ax[r, c].axis("off")
        if c < len(pick):
            i = int(pick[c]); j = int(nn_f[i]); ax[r, c].imshow(np.hstack([big(f_files[i]), big(p_files[j])]), cmap="gray")
            ax[r, c].set_title(f"bits {lo}-{hi} | Figshare {f_y[i]} | PCOSGen {p_y[j]}", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/pair_check_cross.png", dpi=110); plt.show()
print("[C3] Left = Figshare image; right = nearest PCOSGen image.")
print("     Visually inspect whether each pair represents the same scan.")
