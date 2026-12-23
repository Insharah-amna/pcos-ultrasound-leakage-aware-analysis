# =============================================================================
# CROSS-DATASET DIAGNOSTIC: PCOSGen <-> Figshare
#
# Purpose:
# Evaluate cross-dataset classification transfer using frozen
# EfficientNetV2B3 features and a logistic-regression linear probe.
#
# Analyses:
# X1: Train on PCOSGen and test on Figshare.
# X2: Train on Figshare and test on PCOSGen.
# X3: Measure cross-dataset image similarity using a 256-bit
#     orientation-invariant difference hash.
#
# Important:
# Figshare labels are confounded with image source. Therefore, these
# transfer experiments are diagnostic analyses, NOT independent
# validation of clinical generalisation.
#
# Requires:
# PCOSGen feature cache, PCOSGen group CSV, PCOSGen images,
# Figshare images and GPU access.
#
# Update FIGSHARE_DIR to the local Figshare dataset directory.
# =============================================================================
import os, glob, time, warnings
import numpy as np, pandas as pd, cv2
from tensorflow.keras.applications import EfficientNetV2B3
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
warnings.filterwarnings("ignore")

FIGSHARE_DIR = "/kaggle/input/datasets/momochan1/pcos-figshare-dataset/PCOS_figshare"
OUT_DIR, IMG, GAUSS_K, GAUSS_SIGMA = "/kaggle/working", 224, 5, 1.0
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# ---------------- PCOSGen (cached features + labels + file list)
gcsv = (glob.glob("/kaggle/input/**/PCOSGen_PCO_visible_groups.csv", recursive=True) + glob.glob(f"{OUT_DIR}/PCOSGen_PCO_visible_groups.csv"))[0]
dp = pd.read_csv(gcsv); p_files, p_y = dp["file"].tolist(), dp["label"].values.astype(int)
_pc = glob.glob(f"{OUT_DIR}/pcosgen_feats_{len(p_y)}.npz") + glob.glob(f"/kaggle/input/**/pcosgen_feats_{len(p_y)}.npz", recursive=True)
Xp = np.load(_pc[0], allow_pickle=True)["EfficientNetV2B3"] if _pc else None     # None -> re-extracted below (fresh session)
assert os.path.exists(p_files[0]), "PCOSGen images not found: attach the PCOSGen dataset (same path as before) to this notebook."

# ---------------- Figshare (discover, load, extract)
def fig_label(path):
    s = os.path.basename(os.path.dirname(path)).lower().replace(" ", "").replace("-", "").replace("_", "")
    if any(k in s for k in ["noninfect", "notinfect", "nonpcos", "notpcos", "normal", "healthy"]): return 0
    if any(k in s for k in ["infect", "pcos"]): return 1
    return None
f_files = sorted(str(p) for p in __import__("pathlib").Path(FIGSHARE_DIR).rglob("*") if p.suffix.lower() in EXT)
f_lab = [fig_label(p) for p in f_files]; keep = [i for i, v in enumerate(f_lab) if v is not None]
f_files = [f_files[i] for i in keep]; f_y = np.array([f_lab[i] for i in keep]).astype(int)
print(f"Figshare: {len(f_files)} images | positives {100*f_y.mean():.1f}%  (expected ~11,784 with 5,000/6,784)")
assert len(f_files) > 0 and len(set(f_y)) == 2, "check FIGSHARE_DIR / folder names"

fcache = f"{OUT_DIR}/figshare_effnet_{len(f_files)}.npz"
def load_batchwise(files, want_gray64=True):
    imgs = np.zeros((len(files), IMG, IMG, 3), np.uint8); g64 = np.zeros((len(files), 64, 64), np.uint8)
    for i, p in enumerate(files):
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        g64[i] = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA)
        imgs[i] = cv2.resize(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (GAUSS_K, GAUSS_K), GAUSS_SIGMA), (IMG, IMG), interpolation=cv2.INTER_AREA)
    return imgs, g64
t0 = time.time()
if os.path.exists(fcache):
    z = np.load(fcache); Xf, Gf = z["X"], z["G"]; print("loaded cached Figshare features")
else:
    imgs, Gf = load_batchwise(f_files); print(f"Figshare images loaded in {time.time()-t0:.0f}s")
    m = EfficientNetV2B3(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG, IMG, 3))
    Xf = np.concatenate([m.predict(imgs[i:i+64].astype("float32"), verbose=0) for i in range(0, len(imgs), 64)]); del imgs
    np.savez_compressed(fcache, X=Xf, G=Gf); print(f"features extracted, total {time.time()-t0:.0f}s")

if Xp is None:
    print("PCOSGen feature cache not found -> extracting EfficientNetV2B3 features for PCOSGen (about 2 min)")
    imgs_p, _ = load_batchwise(p_files)
    m = EfficientNetV2B3(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG, IMG, 3))
    Xp = np.concatenate([m.predict(imgs_p[i:i+64].astype("float32"), verbose=0) for i in range(0, len(imgs_p), 64)]); del imgs_p
    np.savez_compressed(f"{OUT_DIR}/pcosgen_effnet_only_{len(p_y)}.npz", X=Xp)

# ---------------- X1 / X2 transfer
def prf(yy, p, thr=0.5):
    pr = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(yy, pr, labels=[0, 1]).ravel()
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return dict(auc=roc_auc_score(yy, p), prauc=average_precision_score(yy, p), bacc=(se + sp) / 2, sens=se, spec=sp)
def fit_predict(Xa, ya, Xb):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.01, class_weight="balanced")).fit(Xa, ya).predict_proba(Xb)[:, 1]
print("\nTransfer with a linear probe on EfficientNetV2B3 features (chance AUC 0.5):")
for nm, (Xa, ya, Xb, yb) in {"X1 train PCOSGen -> test Figshare": (Xp, p_y, Xf, f_y), "X2 train Figshare -> test PCOSGen": (Xf, f_y, Xp, p_y)}.items():
    m = prf(yb, fit_predict(Xa, ya, Xb))
    print(f"   {nm:36s} AUC {m['auc']:.3f} | PR-AUC {m['prauc']:.3f} (base rate {yb.mean():.3f}) | bal.acc {100*m['bacc']:.1f} | sens {100*m['sens']:.1f} | spec {100*m['spec']:.1f}")
print("   reference (within-dataset): PCOSGen group-aware CV AUC 0.947; Figshare random/group split ~0.99+ (shortcut-driven)")

# ---------------- X3 dataset overlap (fine hash)
def dh256(g):
    s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA); return (s[:, 1:] > s[:, :-1]).ravel().astype(np.float32)
Gp = np.stack([cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA) for p in p_files])
Hf = np.stack([dh256(g) for g in Gf])
ham = lambda A, B: A.sum(1)[:, None] + B.sum(1)[None, :] - 2 * (A @ B.T)
D = None
for k in range(8):
    f = Gp if k < 4 else Gp[:, :, ::-1]; Hp = np.stack([dh256(np.ascontiguousarray(x)) for x in np.rot90(f, k % 4, axes=(1, 2))])
    Dk = ham(Hf, Hp); D = Dk if D is None else np.minimum(D, Dk)
print("\nX3 overlap between datasets (share of images with a twin in the OTHER dataset):")
for T in [0, 5, 10, 20]:
    print(f"   T<={T:<2}: Figshare imgs with twin in PCOSGen {100*np.mean(D.min(1)<=T):5.1f}% | PCOSGen imgs with twin in Figshare {100*np.mean(D.min(0)<=T):5.1f}%")
print("\nInterpretation:")
print("  Cross-dataset transfer is a diagnostic of dataset generalisation,")
print("  not proof of clinical generalisation.")
print("  Interpret transfer metrics alongside within-dataset results and")
print("  the known Figshare source-label confounding.")
print("  Hash similarity indicates visual similarity, not definitive")
print("  confirmation that two images are the same scan.")
