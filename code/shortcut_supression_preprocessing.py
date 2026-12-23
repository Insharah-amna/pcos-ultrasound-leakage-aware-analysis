# =============================================================================
# SHORTCUT-SUPPRESSION TEST (self-contained; PCOSGen, grp60 group-aware CV)
# Normalise the framing before the model sees it:
#   1) crop to the non-black scan area  2) resize to a fixed square
#   3) per-image histogram equalisation (removes brightness/contrast differences)
# Then re-measure: if content-free baselines fall toward chance but the deep probe stays
# high, more of the signal is likely scan content; if the deep probe falls with them,
# most of it was framing/appearance. Compare with the 'before' numbers printed alongside.
# Needs: groups CSV + GPU + Internet (EfficientNetV2B3 weights are re-downloaded if needed).
# =============================================================================
import glob, time, warnings
import numpy as np, pandas as pd, cv2
from tensorflow.keras.applications import EfficientNetV2B3
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
warnings.filterwarnings("ignore")

GROUP_COL, SEED, OUT_DIR, IMG, THR, FRAME = "grp60", 42, "/kaggle/working", 224, 15, 0.20
gcsv = (glob.glob("/kaggle/input/**/PCOSGen_PCO_visible_groups.csv", recursive=True) + glob.glob(f"{OUT_DIR}/PCOSGen_PCO_visible_groups.csv"))[0]
df = pd.read_csv(gcsv); files, y, groups = df["file"].tolist(), df["label"].values.astype(int), df[GROUP_COL].values; N = len(y)

def normalise(p):
    g = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
    m = cv2.GaussianBlur(g, (5, 5), 0) > THR
    rows, cols = np.where(m.mean(1) > 0.05)[0], np.where(m.mean(0) > 0.05)[0]          # robust to small text / UI bars
    if len(rows) < 20 or len(cols) < 20: rows, cols = np.arange(g.shape[0]), np.arange(g.shape[1])
    c = cv2.resize(g[rows.min():rows.max() + 1, cols.min():cols.max() + 1], (IMG, IMG), interpolation=cv2.INTER_AREA)
    geo = cv2.resize((c > THR).astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA).ravel()   # geometry left AFTER cropping
    c = cv2.equalizeHist(cv2.GaussianBlur(c, (5, 5), 1.0))
    return np.repeat(c[..., None], 3, 2), geo, cv2.resize(c, (16, 16), interpolation=cv2.INTER_AREA).ravel() / 255.0

imgs = np.zeros((N, IMG, IMG, 3), np.uint8); GEO = np.zeros((N, 256), np.float32); TINY = np.zeros((N, 256), np.float32)
t0 = time.time()
for i, p in enumerate(files): imgs[i], GEO[i], TINY[i] = normalise(p)
print(f"normalised {N} images in {time.time()-t0:.0f}s")

M = int(FRAME * IMG)
def centre_only(b): o = np.zeros_like(b); o[:, M:-M, M:-M] = b[:, M:-M, M:-M]; return o
def border_only(b): o = b.copy(); o[:, M:-M, M:-M] = 0; return o
model = EfficientNetV2B3(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG, IMG, 3))
ext = lambda fn: np.concatenate([model.predict(fn(imgs[i:i+64]).astype("float32"), verbose=0) for i in range(0, N, 64)])
t0 = time.time(); FULL, CEN, BOR = ext(lambda b: b), ext(centre_only), ext(border_only); print(f"features extracted in {time.time()-t0:.0f}s")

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

BEFORE = {"FULL": 0.947, "CENTRE": 0.940, "BORDER": 0.933, "GEOMETRY": 0.879, "THUMBNAIL": 0.865}   # AUCs from the earlier un-normalised runs
print(f"\nAFTER normalisation | group-aware 5-fold CV ({GROUP_COL}) | chance: bal.acc 50, AUC 0.5, PR-AUC {y.mean():.3f}")
for key, nm, X, C in [("FULL", "EffNetV2B3 FULL (normalised)", FULL, 0.01), ("CENTRE", "EffNetV2B3 CENTRE only", CEN, 0.01),
                      ("BORDER", "EffNetV2B3 BORDER only", BOR, 0.01), ("GEOMETRY", "low-level geometry (after crop)", GEO, 0.1),
                      ("THUMBNAIL", "equalised 16x16 thumbnail", TINY, 0.1)]:
    p = probe(X, C); m = prf(y, p); lo, hi = boot(y, p, groups)
    print(f"   {nm:46s} bal.acc {100*m['bacc']:5.1f} [{100*lo[0]:.1f},{100*hi[0]:.1f}] | AUC {m['auc']:.3f} [{lo[1]:.3f},{hi[1]:.3f}] "
          f"| PR-AUC {m['prauc']:.3f} | AUC before: {BEFORE[key]:.3f}")
print("\nReading guide:")
print("  Compare normalised results with the earlier unnormalised results.")
print("  A drop in low-level descriptor performance suggests that")
print("  cropping and intensity normalisation reduced some appearance cues.")
print("  If FULL remains strong, the deep representation retains predictive")
print("  information after these preprocessing steps.")
print("  This does not establish that all framing shortcuts were removed.")
print("  Report the observed results without treating either outcome as proof.")
