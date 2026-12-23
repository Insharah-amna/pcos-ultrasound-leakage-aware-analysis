# =============================================================================
# ROBUST-TRAINING EXPERIMENT. Hypothesis: if we fine-tune EfficientNetV2B3 with augmentations that
# destroy framing cues (zoom / aspect / crop / rotation / brightness / contrast / random region drop-out), the
# model must rely more on scan content, so its EXTERNAL performance should clearly beat the content-free floors.
# SUCCESS CRITERION (fixed in advance): external AUC (train Figshare -> test PCOSGen images with no twin in
# Figshare) exceeds the fan-geometry-only floor, with a cluster-bootstrap 95% CI of the difference above 0.
# A failure is a valid, reportable result.
# Part [A]: group-aware 5-fold CV on PCOSGen (standard vs robust augmentation)   -> within-dataset effect
# Part [B]: external test, overlap removed (> EXT_T bits), vs geometry/thumbnail/histogram floors
# Needs: PCOSGen images + groups CSV, Figshare images, GPU, Internet (ImageNet weights).
# FIRST RUN WITH QUICK = True (about 10-15 min smoke test), then set QUICK = False for the real run.
# =============================================================================
import os, glob, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetV2B3
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
warnings.filterwarnings("ignore")

QUICK = True                                    # smoke test: 1 fold, 1 epoch each, 1 condition, tiny Figshare subset
RUN_CV, RUN_EXTERNAL = True, True
FIGSHARE_DIR = "/kaggle/input/datasets/momochan1/pcos-figshare-dataset/PCOS_figshare"
GROUP_COL, SEED, IMG, BATCH, EXT_T = "grp60", 42, 224, 32, 40
CONDITIONS = ["standard", "robust"]
EPOCHS_HEAD, EPOCHS_FT, LR_HEAD, LR_FT, N_FOLDS_RUN, FIG_TRAIN_N = 2, 4, 1e-3, 3e-5, 5, 4000
if QUICK: CONDITIONS, EPOCHS_HEAD, EPOCHS_FT, N_FOLDS_RUN, FIG_TRAIN_N = ["robust"], 1, 1, 1, 400
OUT_DIR = "/kaggle/working"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
find = lambda pat: glob.glob(f"{OUT_DIR}/{pat}") + glob.glob(f"/kaggle/input/**/{pat}", recursive=True)
print("TF", tf.__version__, "| GPUs:", len(tf.config.list_physical_devices("GPU")), "| QUICK =", QUICK)

# ------------------------------ data -----------------------------------------
def load_pairs(files):
    X = np.zeros((len(files), IMG, IMG, 3), np.uint8); G = np.zeros((len(files), 64, 64), np.uint8)
    for i, p in enumerate(files):
        im = cv2.imread(p, cv2.IMREAD_COLOR); G[i] = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA)
        X[i] = cv2.resize(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (5, 5), 1.0), (IMG, IMG), interpolation=cv2.INTER_AREA)
    return X, G
dp = pd.read_csv(find("PCOSGen_PCO_visible_groups.csv")[0]); p_files, y, groups = dp["file"].tolist(), dp["label"].values.astype(int), dp[GROUP_COL].values; N = len(y)
assert os.path.exists(p_files[0]), "attach the PCOSGen images dataset"
t0 = time.time(); Xp, Gp = load_pairs(p_files); print(f"PCOSGen loaded {Xp.shape} in {time.time()-t0:.0f}s | positives {100*y.mean():.1f}%")

# ------------------------------ augmentation ---------------------------------
class RandomRegionDrop(layers.Layer):                          # blanks a random rectangle -> no single region can carry the label
    def __init__(self, p=0.5, lo=0.1, hi=0.4, **kw): super().__init__(**kw); self.p, self.lo, self.hi = p, lo, hi
    def call(self, x, training=None):
        if not training: return x
        B = tf.shape(x)[0]; H = W = float(IMG)
        area = tf.random.uniform([B], self.lo, self.hi); asp = tf.exp(tf.random.uniform([B], -0.7, 0.7))
        hh = tf.minimum(tf.sqrt(area / asp), 1.0) * H; ww = tf.minimum(tf.sqrt(area * asp), 1.0) * W
        y0 = tf.random.uniform([B]) * (H - hh); x0 = tf.random.uniform([B]) * (W - ww)
        ys = tf.cast(tf.range(IMG), tf.float32)[None, :, None]; xs = tf.cast(tf.range(IMG), tf.float32)[None, None, :]
        m = (ys >= y0[:, None, None]) & (ys < (y0 + hh)[:, None, None]) & (xs >= x0[:, None, None]) & (xs < (x0 + ww)[:, None, None])
        m = m & (tf.random.uniform([B]) < self.p)[:, None, None]
        return tf.where(m[..., None], tf.zeros_like(x), x)
def make_aug(kind):
    if kind == "standard": return keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(10 / 360), layers.RandomZoom(0.1)])
    return keras.Sequential([layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.25, fill_mode="constant"),
        layers.RandomZoom(height_factor=(-0.35, 0.25), width_factor=(-0.35, 0.25), fill_mode="constant"),      # changes zoom AND aspect
        layers.RandomTranslation(0.2, 0.2, fill_mode="constant"), layers.RandomContrast(0.4),
        layers.RandomBrightness(0.3, value_range=(0, 255)), RandomRegionDrop(0.5)])

# ------------------------------ model ----------------------------------------
def fit_model(Xtr, ytr, kind, seed=SEED):
    tf.keras.utils.set_random_seed(seed); aug = make_aug(kind)
    base = EfficientNetV2B3(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG, IMG, 3)); base.trainable = False
    inp = keras.Input((IMG, IMG, 3)); h = layers.Lambda(lambda t: tf.clip_by_value(t, 0.0, 255.0))(aug(inp))     # augmentation runs ON THE GPU, only while training
    x = layers.Dropout(0.3)(base(h, training=False)); model = keras.Model(inp, layers.Dense(1, activation="sigmoid")(x))
    n0, n1 = (ytr == 0).sum(), (ytr == 1).sum(); sw = np.where(ytr == 1, len(ytr) / (2 * n1), len(ytr) / (2 * n0)).astype("float32")
    def ds():
        d = tf.data.Dataset.from_tensor_slices((Xtr, ytr.astype("float32"), sw)).shuffle(len(Xtr), seed=seed).batch(BATCH)
        return d.map(lambda a, t, w: (tf.cast(a, tf.float32), t, w)).prefetch(2)
    model.compile(keras.optimizers.Adam(LR_HEAD), "binary_crossentropy"); model.fit(ds(), epochs=EPOCHS_HEAD, verbose=2)       # verbose=2: one line per epoch
    base.trainable = True
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization): l.trainable = False
    model.compile(keras.optimizers.Adam(LR_FT), "binary_crossentropy"); model.fit(ds(), epochs=EPOCHS_FT, verbose=2)
    return model
predict = lambda m, X: np.concatenate([m.predict(X[i:i+64].astype("float32"), verbose=0).ravel() for i in range(0, len(X), 64)])

def prf(yy, p, thr=0.5):
    pr = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(yy, pr, labels=[0, 1]).ravel()
    return dict(bacc=(tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) / 2, auc=roc_auc_score(yy, p), prauc=average_precision_score(yy, p))
def boot(yy, pa, gg, pb=None, B=300):
    rng = np.random.default_rng(0); ug = np.unique(gg); ix = {g: np.where(gg == g)[0] for g in ug}; s = []
    for _ in range(B):
        ii = np.concatenate([ix[g] for g in rng.choice(ug, len(ug))])
        if len(set(yy[ii])) > 1: s.append(roc_auc_score(yy[ii], pa[ii]) - (roc_auc_score(yy[ii], pb[ii]) if pb is not None else 0))
    return np.percentile(s, [2.5, 97.5])
RES = {}

# ------------------------------ [A] grouped CV -------------------------------
if RUN_CV:
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(y, y, groups))[:N_FOLDS_RUN]
    seen = np.zeros(N, bool); oof = {c: np.zeros(N) for c in CONDITIONS}; t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        seen[te] = True
        for c in CONDITIONS:
            m = fit_model(Xp[tr], y[tr], c); oof[c][te] = predict(m, Xp[te]); keras.backend.clear_session(); del m
            print(f"fold {f+1}/{len(folds)} | {c:8s} | fold AUC {roc_auc_score(y[te], oof[c][te]):.3f} | {time.time()-t0:.0f}s elapsed")
    print(f"\n[A] PCOSGen group-aware CV ({GROUP_COL}), {len(folds)} fold(s), n={seen.sum()} | chance AUC 0.5, PR-AUC {y[seen].mean():.3f}")
    for c in CONDITIONS:
        m = prf(y[seen], oof[c][seen]); lo, hi = boot(y[seen], oof[c][seen], groups[seen]); RES.setdefault("cv", {})[c] = dict(m, auc_ci=[float(lo), float(hi)])
        print(f"   fine-tuned, {c:8s} augmentation | bal.acc {100*m['bacc']:5.1f} | AUC {m['auc']:.3f} [{lo:.3f},{hi:.3f}] | PR-AUC {m['prauc']:.3f}")
    print("   reference (earlier runs, all 5 folds): frozen features + LogReg AUC 0.947 | floors: thumbnail 0.877, geometry 0.874, brightness 0.857")
    del oof

# ------------------------------ [B] external ---------------------------------
if RUN_EXTERNAL:
    def fig_label(path):
        s = os.path.basename(os.path.dirname(path)).lower().replace(" ", "").replace("-", "").replace("_", "")
        if any(k in s for k in ["noninfect", "notinfect", "nonpcos", "notpcos", "normal", "healthy"]): return 0
        if any(k in s for k in ["infect", "pcos"]): return 1
        return None
    f_files = sorted(str(p) for p in Path(FIGSHARE_DIR).rglob("*") if p.suffix.lower() in EXTS)
    lab = [fig_label(p) for p in f_files]; kp = [i for i, v in enumerate(lab) if v is not None]
    f_files = [f_files[i] for i in kp]; fy = np.array([lab[i] for i in kp]).astype(int); nF = len(f_files)
    gc = find(f"figshare_effnet_{nF}.npz") + find(f"figshare_gray64_{nF}.npz"); t0 = time.time()
    if gc: Gf = np.load(gc[0])["G"]
    else:
        print("Figshare gray cache not found -> reading all Figshare images once for the overlap check (about 10 min)")
        Gf = np.stack([cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA) for p in f_files])
        np.savez_compressed(f"{OUT_DIR}/figshare_gray64_{nF}.npz", G=Gf)
    def dh256(g):
        s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA); return (s[:, 1:] > s[:, :-1]).ravel().astype(np.float32)
    ham = lambda A, B: A.sum(1)[:, None] + B.sum(1)[None, :] - 2 * (A @ B.T)
    Hf = np.stack([dh256(g) for g in Gf]); Dm = None
    for k in range(8):
        f = Gp if k < 4 else Gp[:, :, ::-1]; Hp = np.stack([dh256(np.ascontiguousarray(x)) for x in np.rot90(f, k % 4, axes=(1, 2))])
        Dk = ham(Hf, Hp); Dm = Dk if Dm is None else np.minimum(Dm, Dk)
    keepP = Dm.min(0) > EXT_T; del Dm
    print(f"\nFigshare {nF} imgs | PCOSGen test set without a Figshare twin (> {EXT_T} bits): n={keepP.sum()} (pos {100*y[keepP].mean():.1f}%) | prep {time.time()-t0:.0f}s")
    rng = np.random.default_rng(SEED); half = FIG_TRAIN_N // 2
    idx = np.concatenate([rng.choice(np.where(fy == c)[0], min(half, (fy == c).sum()), replace=False) for c in (0, 1)])
    XfT, fyT = load_pairs([f_files[i] for i in idx])[0], fy[idx]; GfT = Gf[idx]
    print(f"Figshare training subset: {len(idx)} images (pos {100*fyT.mean():.1f}%)")
    Xte, yte, gte = Xp[keepP], y[keepP], groups[keepP]; preds = {}
    EXT_SEEDS = [SEED] if QUICK else [42, 43, 44]                    # same Figshare subset, different training seeds
    for c in CONDITIONS:
        for s in EXT_SEEDS:
            m = fit_model(XfT, fyT, c, seed=s); preds[f"fine-tuned, {c} aug (seed {s})"] = predict(m, Xte); keras.backend.clear_session(); del m
    def feats(G, kind):
        if kind == "geometry": return np.stack([cv2.resize((g > 10).astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA).ravel() for g in G])
        if kind == "thumbnail": return np.stack([cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA).ravel() / 255.0 for g in G])
        return np.stack([np.histogram(g, bins=32, range=(0, 255))[0] / g.size for g in G]).astype(np.float32)
    floors = {}
    for kind in ["geometry", "thumbnail", "histogram"]:
        floors[kind] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.1, class_weight="balanced")).fit(feats(GfT, kind), fyT).predict_proba(feats(Gp[keepP], kind))[:, 1]
    floors_full = {kind: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.1, class_weight="balanced")).fit(feats(Gf, kind), fy).predict_proba(feats(Gp[keepP], kind))[:, 1]
                   for kind in ["geometry", "thumbnail", "histogram"]}                          # floors may use ALL Figshare images (stronger, conservative)
    gfloor = floors_full["geometry"] if roc_auc_score(yte, floors_full["geometry"]) > roc_auc_score(yte, floors["geometry"]) else floors["geometry"]
    print(f"\n[B] EXTERNAL: train on {len(idx)} Figshare images -> test PCOSGen (no Figshare twin), n={keepP.sum()} | chance AUC 0.5")
    print("    NOTE: Figshare labels are source-confounded and not equal to 'polycystic visible'; PCOSGen test has few positives (wide CIs).")
    allp = list(preds.items()) + [(f"floor: {k} only (same {len(idx)} imgs)", v) for k, v in floors.items()] + [(f"floor: {k} only (ALL Figshare)", v) for k, v in floors_full.items()]
    for nm, pp in allp:
        lo, hi = boot(yte, pp, gte); print(f"   {nm:44s} AUC {roc_auc_score(yte, pp):.3f} [{lo:.3f},{hi:.3f}] | PR-AUC {average_precision_score(yte, pp):.3f}")
    RES["external"] = {nm: float(roc_auc_score(yte, pp)) for nm, pp in allp}
    print(f"\n    SUCCESS CRITERION vs the STRONGER geometry floor (AUC {roc_auc_score(yte, gfloor):.3f}); CI of the difference must be entirely > 0:")
    met = {}
    for nm, pp in preds.items():
        lo, hi = boot(yte, pp, gte, pb=gfloor); met[nm] = lo > 0
        print(f"      {nm:40s} diff {roc_auc_score(yte, pp) - roc_auc_score(yte, gfloor):+.3f} [{lo:+.3f},{hi:+.3f}] -> {'MET' if lo > 0 else 'NOT met'}")
    for c in CONDITIONS:
        ks = [k for k in met if f"{c} aug" in k]; print(f"    {c} augmentation: criterion met in {sum(met[k] for k in ks)}/{len(ks)} seeds")
with open(f"{OUT_DIR}/robust_training_results{'_QUICK' if QUICK else ''}.json", "w") as fh: json.dump(RES, fh, indent=2, default=float)
print("\nDone. If QUICK was True: check there were no errors, then set QUICK = False for the real run (about 60-90 min).")
