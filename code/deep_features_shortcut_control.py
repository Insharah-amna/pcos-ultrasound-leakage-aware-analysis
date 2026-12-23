# =============================================================================
# DEEP-FEATURE SHORTCUT CONTROL (self-contained; PCOSGen, grp60 group-aware CV)
# Question: is the ~0.94 AUC of the deep-feature probe coming from the scan CONTENT
# or from FRAMING cues (zoom, crop, fan geometry, brightness)?
#   probes on EfficientNetV2B3 features of: full image | centre-only | border-only
#   plus low-level baselines: fan-geometry mask only | intensity histogram only
# Needs: cached features from pcosgen_grouped_evaluation.py (full-image features are reused),
#        groups CSV, GPU. Re-extracts features for 2 masked variants (~2-3 min).
# =============================================================================
import os, glob, time, warnings
import numpy as np, pandas as pd, cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import EfficientNetV2B3
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
warnings.filterwarnings("ignore")

GROUP_COL, SEED, OUT_DIR, IMG = "grp60", 42, "/kaggle/working", 224
GAUSS_K, GAUSS_SIGMA, FRAME = 5, 1.0, 0.20          # frame width = 20% of the image on each side
gcsv = (glob.glob("/kaggle/input/**/PCOSGen_PCO_visible_groups.csv", recursive=True) + glob.glob(f"{OUT_DIR}/PCOSGen_PCO_visible_groups.csv"))[0]
df = pd.read_csv(gcsv); files, y, groups = df["file"].tolist(), df["label"].values.astype(int), df[GROUP_COL].values; N = len(y)
fc = glob.glob(f"{OUT_DIR}/pcosgen_feats_{N}.npz"); assert fc, "run pcosgen_grouped_evaluation.py first (feature cache)."
FULL = np.load(fc[0], allow_pickle=True)["EfficientNetV2B3"]
assert FULL.shape[0] == N, "Full-feature cache does not match the groups CSV."

# ---- load images once (same preprocessing as before) + low-level features
PCOSGEN_DIR = "/kaggle/input/datasets/momochan1/pcosgen-dataset"

files = [
    os.path.join(PCOSGEN_DIR, split, "images", filename)
    for filename, split in zip(df["file"], df["official_split"])
]

missing = [p for p in files if not os.path.exists(p)]
assert not missing, f"{len(missing)} PCOSGen images not found. Example: {missing[:3]}"

imgs = np.zeros((N, IMG, IMG, 3), np.uint8)
GEO = np.zeros((N, 256), np.float32)
HIST = np.zeros((N, 32), np.float32)

t0 = time.time()
for i, p in enumerate(files):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    assert im is not None, f"Could not read image: {p}"

    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    GEO[i] = cv2.resize(
        (g > 10).astype(np.float32),
        (16, 16),
        interpolation=cv2.INTER_AREA
    ).ravel()

    HIST[i] = np.histogram(
        g, bins=32, range=(0, 255)
    )[0] / g.size

    imgs[i] = cv2.resize(
        cv2.GaussianBlur(
            cv2.cvtColor(im, cv2.COLOR_BGR2RGB),
            (GAUSS_K, GAUSS_K),
            GAUSS_SIGMA
        ),
        (IMG, IMG),
        interpolation=cv2.INTER_AREA
    )

print(f"Loaded {N} images in {time.time()-t0:.0f}s")

M = int(FRAME * IMG)
def centre_only(b): o = np.zeros_like(b); o[:, M:-M, M:-M] = b[:, M:-M, M:-M]; return o
def border_only(b): o = b.copy(); o[:, M:-M, M:-M] = 0; return o
model = EfficientNetV2B3(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG, IMG, 3))   # built-in preprocessing (0-255)
def extract(fn):
    return np.concatenate([model.predict(fn(imgs[i:i+64]).astype("float32"), verbose=0) for i in range(0, N, 64)])
t0 = time.time(); CEN = extract(centre_only); BOR = extract(border_only); print(f"masked features extracted in {time.time()-t0:.0f}s")
del imgs

# ---- group-aware CV probes
def prf(yy, p, thr=0.5):
    pr = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(yy, pr, labels=[0, 1]).ravel()
    return dict(bacc=(tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) / 2, auc=roc_auc_score(yy, p), prauc=average_precision_score(yy, p))
def boot(yy, p, gg, B=300):
    rng = np.random.default_rng(SEED); ug = np.unique(gg); ix = {g: np.where(gg == g)[0] for g in ug}; s = []
    for _ in range(B):
        ii = np.concatenate([ix[g] for g in rng.choice(ug, len(ug))])
        if len(set(yy[ii])) > 1: s.append([prf(yy[ii], p[ii])["bacc"], roc_auc_score(yy[ii], p[ii])])
    return np.percentile(s, [2.5, 97.5], axis=0)
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(y, y, groups))
def probe(X, C):
    p = np.zeros(N)
    for tr, te in folds:
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=C, class_weight="balanced")).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p
print(f"\nGroup-aware 5-fold CV ({GROUP_COL}) | chance: bal.acc 50, AUC 0.5, PR-AUC {y.mean():.3f}")
for nm, X, C in [("EffNetV2B3 FULL image", FULL, 0.01), ("EffNetV2B3 CENTRE only (frame masked)", CEN, 0.01),
                 ("EffNetV2B3 BORDER only (centre masked)", BOR, 0.01),
                 ("low-level: fan GEOMETRY mask 16x16", GEO, 0.1), ("low-level: intensity HISTOGRAM", HIST, 0.1)]:
    p = probe(X, C); m = prf(y, p); lo, hi = boot(y, p, groups)
    print(f"   {nm:42s} bal.acc {100*m['bacc']:5.1f} [{100*lo[0]:.1f},{100*hi[0]:.1f}] | AUC {m['auc']:.3f} [{lo[1]:.3f},{hi[1]:.3f}] | PR-AUC {m['prauc']:.3f}")
print("\nReading guide:")
print(" - Border-only performance approaching FULL suggests that framing or")
print("   acquisition-related information contributes substantially.")
print(" - Centre-only performance approaching FULL, with lower border-only")
print("   and low-level baseline performance, supports a greater contribution")
print("   from information in the central scan region.")
print(" - Geometry and intensity baselines may retain some anatomical signal.")
print(" - Border-only is not a pure no-anatomy control; interpret differences")
print("   comparatively rather than as definitive proof of shortcut learning.")
