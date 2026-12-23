# =============================================================================
# MMFEDL-DPCOS PIPELINE EVALUATION ON PCOSGen
#
# Pipeline:
# Gaussian filtering -> five frozen ImageNet backbones -> feature
# concatenation -> Regularized Stacked Autoencoder (RSAE).
#
# A. Primary evaluation: stratified group-aware 5-fold cross-validation,
#    keeping near-duplicate clusters together (grp60 by default).
#
#    Comparators:
#    - Metadata-only Random Forest
#    - 16x16 thumbnail Logistic Regression
#    - Fused deep-feature Logistic Regression (linear probe)
#
# B. Reference evaluation: official train/test split, reported separately
#    because near-duplicate overlap may affect its results.
#
# Several RSAE implementation details are assumed because the paper does
# not fully specify them. Class weighting is an additional deviation.
#
# Requires: GPU, Internet access for ImageNet weights, PCOSGen images,
#           and PCOSGen_PCO_visible_groups.csv.
#
# Outputs: cached features, evaluation JSON and OOF prediction archive.
# =============================================================================
import os, glob, json, time, warnings
import numpy as np, pandas as pd, cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.applications import InceptionResNetV2, EfficientNetV2B3, VGG16, ResNet50, InceptionV3
from tensorflow.keras.applications import (inception_resnet_v2 as irv2_m, vgg16 as vgg_m,
                                           resnet50 as rn_m, inception_v3 as iv3_m)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
warnings.filterwarnings("ignore")

# ------------------------------ CONFIG ---------------------------------------
GROUP_COL = "grp60"          # duplicate-cluster column; also try "grp80" as a stress test
PATH_FIX  = None             # e.g. ("/old/prefix", "/new/prefix") if image paths changed
SEED, OUT_DIR, N_FOLDS = 42, "/kaggle/working", 5
FAST = False                 # True: batch 32 (about 10x faster, DEVIATES from paper's batch 5)
# --- paper's stated settings ---
IMG, BATCH, EPOCHS, DROPOUT, LR = 224, (32 if FAST else 5), 50, 0.5, 0.01
# --- ASSUMED (paper silent) ---
GAUSS_K, GAUSS_SIGMA, HIDDEN, L1_ALPHA, PRETRAIN_EPOCHS = 5, 1.0, [1024, 512, 256], 1e-6, 5
BOOT = 300
tf.keras.utils.set_random_seed(SEED)
print("TF", tf.__version__, "| GPUs:", len(tf.config.list_physical_devices("GPU")))

# ------------------------------ DATA -----------------------------------------
cands = glob.glob("/kaggle/input/**/PCOSGen_PCO_visible_groups.csv", recursive=True) + glob.glob(f"{OUT_DIR}/PCOSGen_PCO_visible_groups.csv")
assert cands, "groups CSV not found: upload it as a Kaggle dataset or copy it to /kaggle/working (or ask for the rebuild cell)."
df = pd.read_csv(cands[0]); print("groups file:", cands[0], "|", df.shape)
if PATH_FIX: df["file"] = df["file"].str.replace(PATH_FIX[0], PATH_FIX[1])
files, y, split, groups = df["file"].tolist(), df["label"].values.astype(int), df["official_split"].values, df[GROUP_COL].values
missing = [p for p in files if not os.path.isfile(p)]
assert not missing, (
    f"{len(missing)} image paths are missing. "
    f"Example: {missing[:3]}. Check PATH_FIX."
)
N = len(y); print(f"N={N} | positives {y.mean()*100:.1f}% | groups ({GROUP_COL}) {len(np.unique(groups))} | official split {dict(pd.Series(split).value_counts())}")

BACKBONES = {
    "InceptionResNetV2": (InceptionResNetV2, irv2_m.preprocess_input), "EfficientNetV2B3": (EfficientNetV2B3, lambda x: x),
    "VGG16": (VGG16, vgg_m.preprocess_input), "ResNet50": (ResNet50, rn_m.preprocess_input), "InceptionV3": (InceptionV3, iv3_m.preprocess_input)}
cache = f"{OUT_DIR}/pcosgen_feats_{N}.npz"
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True)

    assert list(z["files"]) == files, (
        "Cached feature file order does not match the groups CSV."
    )

    FEATS = {k: z[k] for k in BACKBONES}
    META, TINY = z["meta"], z["tiny"]

    for name, feat in FEATS.items():
        assert feat.shape[0] == N, f"{name} cache has an incorrect row count."

    assert META.shape[0] == N and TINY.shape[0] == N

    print("Loaded cached features:", cache)
else:
    imgs = np.zeros((N, IMG, IMG, 3), np.uint8); META = np.zeros((N, 6)); TINY = np.zeros((N, 256), np.float32)
    t0 = time.time()
    for i, p in enumerate(files):
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        assert im is not None, f"Could not read image: {p}"
        h, w = im.shape[:2]
        sz = os.path.getsize(p)
        META[i] = [w, h, sz, w / h, float(p.lower().endswith((".jpg", ".jpeg"))), sz / (w * h)]
        TINY[i] = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (16, 16), interpolation=cv2.INTER_AREA).ravel() / 255.0
        rgb = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (GAUSS_K, GAUSS_K), GAUSS_SIGMA)   # paper: Gaussian filtering
        imgs[i] = cv2.resize(rgb, (IMG, IMG), interpolation=cv2.INTER_AREA)
    print(f"images loaded {time.time()-t0:.0f}s"); FEATS = {}
    for name, (cls, prep) in BACKBONES.items():
        t0 = time.time()
        m = cls(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG, IMG, 3))
        FEATS[name] = np.concatenate([m.predict(prep(imgs[i:i+64].astype("float32")), verbose=0) for i in range(0, N, 64)]).astype("float32")
        print(f"  {name:18s} {FEATS[name].shape} {time.time()-t0:.0f}s"); del m; keras.backend.clear_session()
    np.savez_compressed(cache, files=np.array(files), meta=META, tiny=TINY, **FEATS); del imgs
FUSED = np.concatenate([FEATS[k] for k in BACKBONES], axis=1); print("fused dim:", FUSED.shape[1])

# ------------------------------ RSAE (paper) ---------------------------------
def pretrain(Xtr, lr):
    ws, cur = [], Xtr
    for h in HIDDEN:
        inp = layers.Input((cur.shape[1],))
        enc = layers.Dense(h, activation="relu", kernel_regularizer=regularizers.l1(L1_ALPHA), name="enc")(inp)
        ae = keras.Model(inp, layers.Dense(cur.shape[1])(layers.Dropout(DROPOUT)(enc))); ae.compile(keras.optimizers.Adam(lr), "mse")
        ae.fit(cur, cur, epochs=PRETRAIN_EPOCHS, batch_size=BATCH, verbose=0)
        ws.append(ae.get_layer("enc").get_weights()); cur = keras.Model(inp, enc).predict(cur, batch_size=256, verbose=0); keras.backend.clear_session()
    return ws

def rsae_fit_predict(Xtr, ytr, Xte, lr=LR):
    tf.keras.utils.set_random_seed(SEED); ws = pretrain(Xtr, lr)
    inp = layers.Input((Xtr.shape[1],)); x = inp
    for i, h in enumerate(HIDDEN):
        x = layers.Dropout(DROPOUT)(layers.Dense(h, activation="relu", kernel_regularizer=regularizers.l1(L1_ALPHA), name=f"enc{i}")(x))
    mdl = keras.Model(inp, layers.Dense(1, activation="sigmoid")(x))
    for i, w in enumerate(ws): mdl.get_layer(f"enc{i}").set_weights(w)
    mdl.compile(keras.optimizers.Adam(lr), "binary_crossentropy")
    n0, n1 = (ytr == 0).sum(), (ytr == 1).sum()
    cw = {0: len(ytr) / (2 * n0), 1: len(ytr) / (2 * n1)}          # DEVIATION: class weights (our data is 19.5% positive)
    mdl.fit(Xtr, ytr, epochs=EPOCHS, batch_size=BATCH, verbose=0, class_weight=cw)
    p = mdl.predict(Xte, batch_size=256, verbose=0).ravel(); keras.backend.clear_session(); return p

# ------------------------------ METHODS --------------------------------------
def sk(make, X):
    return lambda tr, te: make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
LR_ = lambda C: (lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=C, class_weight="balanced")))
def rsae(tr, te):
    sc = StandardScaler().fit(FUSED[tr]); return rsae_fit_predict(sc.transform(FUSED[tr]), y[tr], sc.transform(FUSED[te]))
METHODS = {
    "metadata RF (floor)":          sk(lambda: RandomForestClassifier(300, random_state=SEED, n_jobs=-1, class_weight="balanced"), META),
    "16x16 thumbnail LogReg (floor)": sk(LR_(0.1), TINY),
    "fused deep feats LogReg (linear probe)": sk(LR_(0.01), FUSED),
    "MMFEDL-DPCOS RSAE (paper pipeline)": rsae,
}

# ------------------------------ METRICS --------------------------------------
def prf(yy, p, thr=0.5):
    pr = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(yy, pr, labels=[0, 1]).ravel()
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return dict(bacc=(se + sp) / 2, sens=se, spec=sp, auc=roc_auc_score(yy, p), prauc=average_precision_score(yy, p))
def boot(yy, p, gg, B=BOOT):
    rng = np.random.default_rng(SEED); ug = np.unique(gg); ix = {g: np.where(gg == g)[0] for g in ug}; s = []
    for _ in range(B):
        ii = np.concatenate([ix[g] for g in rng.choice(ug, len(ug))])
        if len(set(yy[ii])) > 1: m = prf(yy[ii], p[ii]); s.append([m["bacc"], m["auc"]])
    assert len(s) > 0, "No valid bootstrap samples contained both classes."
    return np.percentile(s, [2.5, 97.5], axis=0)
def table(title, yy, preds, gg):
    print(f"\n{title}\n  chance: bal.acc 50 | AUC 0.5 | PR-AUC {yy.mean():.3f}")
    out = {}
    for nm, p in preds.items():
        m = prf(yy, p); lo, hi = boot(yy, p, gg)
        print(f"  {nm:42s} bal.acc {100*m['bacc']:5.1f} [{100*lo[0]:.1f},{100*hi[0]:.1f}] | sens {100*m['sens']:5.1f} | spec {100*m['spec']:5.1f} | "
              f"AUC {m['auc']:.3f} [{lo[1]:.3f},{hi[1]:.3f}] | PR-AUC {m['prauc']:.3f}")
        out[nm] = dict(m, bacc_ci=[float(lo[0]), float(hi[0])], auc_ci=[float(lo[1]), float(hi[1])])
    return out

# ------------------------------ A) GROUP-AWARE CV (the honest number) --------
t0 = time.time(); oof = {k: np.zeros(N) for k in METHODS}
for f, (tr, te) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(FUSED, y, groups)):
    assert not set(groups[tr]) & set(groups[te])
    for nm, fn in METHODS.items(): oof[nm][te] = fn(tr, te)
    print(f"fold {f+1}/{N_FOLDS} done | train {len(tr)} test {len(te)} (pos {100*y[te].mean():.1f}%) | {time.time()-t0:.0f}s elapsed")
RES = {"group_cv": table(f"[A] GROUP-AWARE {N_FOLDS}-fold CV ({GROUP_COL}) - pooled out-of-fold, cluster-bootstrap 95% CI", y, oof, groups)}

# ----------------------- B) OFFICIAL SPLIT (reference only; potential duplicate leakage) ---------
tr, te = np.where(split == "train")[0], np.where(split == "test")[0]
off = {nm: fn(tr, te) for nm, fn in METHODS.items()}
RES["official_split"] = table("[B] OFFICIAL train->test split (REFERENCE ONLY: near-duplicates cross it; test prevalence differs)", y[te], off, groups[te])

with open(f"{OUT_DIR}/pcosgen_eval_{GROUP_COL}.json", "w") as fh: json.dump(RES, fh, indent=2, default=float)
np.savez_compressed(f"{OUT_DIR}/pcosgen_oof_{GROUP_COL}.npz", y=y, groups=groups, **{k.split(" (")[0]: v for k, v in oof.items()})
print("\nSaved results json + out-of-fold predictions.")
print(
    "Interpretation: compare the RSAE's group-aware CV results with the "
    "descriptor baselines and linear probe. Higher performance suggests "
    "additional predictive value, but does not establish clinical "
    "generalisability or PCOS-specific anatomical learning."
)
