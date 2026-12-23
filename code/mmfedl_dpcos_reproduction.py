# =============================================================================
# MMFEDL-DPCOS REPRODUCTION ATTEMPT
# Reference: Kranthi et al., Scientific Reports 16:9977 (2026).
#
# Pipeline:
# Gaussian filtering -> five frozen ImageNet backbones -> feature
# concatenation -> Regularized Stacked Autoencoder (RSAE) classifier.
#
# Evaluation protocols:
# A. Stratified image-level split (paper-style).
# B. Stratified group-aware split (near-duplicate groups kept together).
#
# Additional analyses not specified in the paper:
# - Near-duplicate leakage audit.
# - Single-backbone ablation.
# - Logistic regression and SVC baselines.
# - Bootstrap confidence intervals.
#
# Several implementation details are assumed because the paper does not
# fully specify them. See configuration comments.
#
# Run as one Kaggle cell.
# Requires GPU and Internet access for ImageNet weight downloads.
#
# Outputs: cached features/predictions, results JSON and training curves.
# =============================================================================
import os, json, time, random, warnings
from pathlib import Path
import numpy as np, cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.applications import (InceptionResNetV2, EfficientNetV2B3,
                                           VGG16, ResNet50, InceptionV3)
from tensorflow.keras.applications import (inception_resnet_v2 as irv2_m, vgg16 as vgg_m,
                                           resnet50 as rn_m, inception_v3 as iv3_m)
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
warnings.filterwarnings("ignore")

# ----------------------------- CONFIG ----------------------------------------
DATA_DIR   = "/kaggle/input"      # root searched recursively for images
OUT_DIR    = "/kaggle/working"
SEED       = 42
IMG_SIZE   = 224                  # ASSUMED (paper does not state input size)
GAUSS_K    = 5                    # ASSUMED kernel size (paper: Gaussian filter, no params)
GAUSS_SIGMA= 1.0                  # ASSUMED sigma
SPLIT      = (0.70, 0.15, 0.15)   # ASSUMED train/val/test (paper gives no split)
# --- values stated in the paper ---
LRS        = [0.01, 0.001]        # paper: 0.01 ; 0.001 added as sanity check (chosen on VAL only)
BATCH      = 5                    # paper
EPOCHS     = 50                   # paper (Methods text; Results table says 500-3000 - inconsistent)
DROPOUT    = 0.5                  # paper
# --- ASSUMED RSAE details (paper gives none) ---
HIDDEN     = [1024, 512, 256]
L1_ALPHA   = 1e-6
PRETRAIN_EPOCHS = 5               # greedy layer-wise pre-training epochs per layer
HASH_T     = 6                    # dHash Hamming distance <= HASH_T => "near-duplicate"
RUN_ABLATION = True               # Table-5-style single-backbone runs (protocol B only)
MAX_PER_CLASS = None              # set e.g. 500 for a quick smoke test

random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
print("TF", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))

# ----------------------------- 1. DATA DISCOVERY -----------------------------
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NEG = ["noninfect", "notinfect", "nonpcos", "notpcos", "nopcos", "normal", "healthy", "non_infect", "not_infect"]
POS = ["infect", "pcos"]
def label_from_folder(p: Path):
    s = p.parent.name.lower().replace(" ", "").replace("-", "").replace("_", "")
    if any(k.replace("_", "") in s for k in NEG): return 0
    if any(k in s for k in POS): return 1
    return None

paths, labels = [], []
for root, _, files in os.walk(DATA_DIR):
    for f in sorted(files):
        p = Path(root) / f
        if p.suffix.lower() in EXT:
            y = label_from_folder(p)
            if y is not None: paths.append(str(p)); labels.append(y)
labels = np.array(labels)
print("\nFolders used for labels (check these are right!):")
for d in sorted({(Path(p).parent.name, int(l)) for p, l in zip(paths, labels)}): print("  ", d)
assert len(paths) > 0 and len(set(labels)) == 2, "Could not find both classes - edit label_from_folder()/DATA_DIR."
if MAX_PER_CLASS:
    keep = np.concatenate([np.where(labels == c)[0][:MAX_PER_CLASS] for c in (0, 1)])
    paths = [paths[i] for i in keep]; labels = labels[keep]
print(f"Images: {len(paths)} | class0(non-PCOS)={np.sum(labels==0)} class1(PCOS)={np.sum(labels==1)}")
print("(Paper: 9000 images, 4500/4500)")

# ----------------------------- 2. PRE-PROCESS + HASHES -----------------------
def dhash_bits(gray):
    g = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten().astype(np.uint8)

BACKBONES = {
    "InceptionResNetV2": (InceptionResNetV2, irv2_m.preprocess_input),
    "EfficientNetV2B3":  (EfficientNetV2B3, lambda x: x),   # has built-in preprocessing (expects 0-255)
    "VGG16":             (VGG16, vgg_m.preprocess_input),
    "ResNet50":          (ResNet50, rn_m.preprocess_input),
    "InceptionV3":       (InceptionV3, iv3_m.preprocess_input),
}
N = len(paths)
meta_cache = f"{OUT_DIR}/meta_{N}.npz"                     # CHECKPOINT: hashes + labels
feat_file = lambda n: f"{OUT_DIR}/feat_{n}_{N}.npy"        # CHECKPOINT: one file per backbone
need_imgs = (not os.path.exists(meta_cache)) or any(not os.path.exists(feat_file(n)) for n in BACKBONES)
if need_imgs:
    imgs, hashes, bad = [], [], []
    t0 = time.time()
    for i, p in enumerate(paths):
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None: bad.append(i); continue
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        hashes.append(dhash_bits(gray))                      # hash on the raw image (pre-filter)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.GaussianBlur(im, (GAUSS_K, GAUSS_K), GAUSS_SIGMA)   # paper: Gaussian filtering
        im = cv2.resize(im, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        imgs.append(im)
    if bad:
        keep = np.setdiff1d(np.arange(len(paths)), bad); labels = labels[keep]; paths = [paths[i] for i in keep]
    X_img = np.stack(imgs); del imgs
    H = np.stack(hashes).astype(np.float32)
    np.savez_compressed(meta_cache, H=H, labels=labels)
    print(f"Loaded {X_img.shape} in {time.time()-t0:.0f}s | unreadable: {len(bad)}")
else:
    X_img = None; z = np.load(meta_cache); H = z["H"].astype(np.float32); labels = z["labels"]
    print("Resumed: hashes/labels and all backbone features found in cache - skipping image loading")

# ----------------------------- 3. LEAKAGE AUDIT + GROUPS ---------------------
def hamming(A, B):
    return A.sum(1)[:, None] + B.sum(1)[None, :] - 2 * (A @ B.T)

D = hamming(H, H); np.fill_diagonal(D, 99)
n_exact = int(((D == 0).any(1)).sum()); n_near = int(((D <= HASH_T).any(1)).sum())
print(f"\n[Audit] images with an exact-hash twin: {n_exact} ({100*n_exact/len(H):.1f}%) | "
      f"with a near-duplicate (<= {HASH_T} bits): {n_near} ({100*n_near/len(H):.1f}%)")
adj = csr_matrix(D <= HASH_T)
n_groups, groups = connected_components(adj, directed=False)
sizes = np.bincount(groups)
print(f"[Audit] near-duplicate groups: {n_groups} | largest group: {sizes.max()} | median size: {int(np.median(sizes))}")
mixed = sum(1 for g in range(n_groups) if len(set(labels[groups == g])) > 1)
print(f"[Audit] groups containing BOTH classes (label-noise red flag): {mixed}")
del D, adj

# ----------------------------- 4. SPLITS -------------------------------------
idx = np.arange(len(labels))
def split_image_level():          # paper-style (random, stratified) - leakage-prone
    tr, tmp = train_test_split(idx, test_size=SPLIT[1]+SPLIT[2], stratify=labels, random_state=SEED)
    va, te = train_test_split(tmp, test_size=SPLIT[2]/(SPLIT[1]+SPLIT[2]), stratify=labels[tmp], random_state=SEED)
    return tr, va, te
def split_group_aware():          # near-duplicate groups never cross splits
    k = 7
    folds = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED).split(idx, labels, groups))
    te, va = folds[0][1], folds[1][1]
    tr = np.setdiff1d(idx, np.concatenate([te, va]))
    return tr, va, te
SPLITS = {"A_image_level(paper-style)": split_image_level(), "B_group_aware(leakage-safe)": split_group_aware()}
for name, (tr, va, te) in SPLITS.items():
    dmin = hamming(H[te], H[tr]).min(1)
    print(f"[{name}] sizes tr/va/te = {len(tr)}/{len(va)}/{len(te)} | test PCOS% = {100*labels[te].mean():.1f} | "
          f"test imgs with near-dup in train: {100*np.mean(dmin<=HASH_T):.1f}% | group overlap tr&te: "
          f"{len(set(groups[tr]) & set(groups[te]))}")

# ----------------------------- 5. FUSED FEATURE EXTRACTION -------------------
FEATS = {}
for name, (cls, prep) in BACKBONES.items():
    if os.path.exists(feat_file(name)):
        FEATS[name] = np.load(feat_file(name)); print(f"{name:18s} loaded from cache {FEATS[name].shape}"); continue
    t0 = time.time()
    m = cls(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    out = [m.predict(prep(X_img[i:i+64].astype("float32")), verbose=0) for i in range(0, len(X_img), 64)]
    FEATS[name] = np.concatenate(out).astype("float32")
    np.save(feat_file(name), FEATS[name])                      # save immediately after each backbone
    print(f"{name:18s} -> {FEATS[name].shape} ({time.time()-t0:.0f}s)")
    del m; keras.backend.clear_session()
FUSED = np.concatenate([FEATS[k] for k in BACKBONES], axis=1)       # fusion = concatenation (ASSUMED)
print("Fused feature dim:", FUSED.shape[1], "(paper does not state it)")
del X_img

# ----------------------------- 6. RSAE ---------------------------------------
def pretrain_stack(Xtr, lr):
    """Greedy layer-wise pre-training of sparse (L1) AEs with dropout after each encoder."""
    weights, cur = [], Xtr
    for i, h in enumerate(HIDDEN):
        inp = layers.Input((cur.shape[1],))
        enc = layers.Dense(h, activation="relu", kernel_regularizer=regularizers.l1(L1_ALPHA), name="enc")(inp)
        dec = layers.Dense(cur.shape[1])(layers.Dropout(DROPOUT)(enc))
        ae = keras.Model(inp, dec); ae.compile(keras.optimizers.Adam(lr), "mse")
        ae.fit(cur, cur, epochs=PRETRAIN_EPOCHS, batch_size=BATCH, verbose=0)
        weights.append(ae.get_layer("enc").get_weights())
        cur = keras.Model(inp, enc).predict(cur, batch_size=256, verbose=0)
        keras.backend.clear_session()
    return weights

def train_rsae(Xtr, ytr, Xva, yva, lr):
    tf.keras.utils.set_random_seed(SEED)
    t0 = time.time()
    ws = pretrain_stack(Xtr, lr)
    inp = layers.Input((Xtr.shape[1],)); x = inp
    for i, h in enumerate(HIDDEN):
        x = layers.Dense(h, activation="relu", kernel_regularizer=regularizers.l1(L1_ALPHA), name=f"enc{i}")(x)
        x = layers.Dropout(DROPOUT)(x)
    model = keras.Model(inp, layers.Dense(1, activation="sigmoid")(x))
    for i, w in enumerate(ws): model.get_layer(f"enc{i}").set_weights(w)
    model.compile(keras.optimizers.Adam(lr), "binary_crossentropy", metrics=["accuracy"])
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=BATCH, verbose=0)
    return model, hist.history, time.time() - t0

# ----------------------------- 7. METRICS ------------------------------------
def metrics(y, p, thr=0.5):
    pr = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    sd = lambda a, b: a / b if b else 0.0
    acc = sd(tp + tn, tp + tn + fp + fn); prec = sd(tp, tp + fp); rec = sd(tp, tp + fn)
    spec = sd(tn, tn + fp); f1 = sd(2 * prec * rec, prec + rec)
    prec_n = sd(tn, tn + fn); f1_n = sd(2 * prec_n * spec, prec_n + spec)
    return dict(acc=acc, prec=prec, sens=rec, spec=spec, f1=f1,
                auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
                # paper-style "Average" rows: macro-average over the two one-vs-rest classes
                macro_prec=(prec + prec_n) / 2, macro_sens=(rec + spec) / 2,
                macro_spec=(spec + rec) / 2, macro_f1=(f1 + f1_n) / 2, cm=[[int(tn), int(fp)], [int(fn), int(tp)]])

def boot_ci(y, p, n=1000):
    rng = np.random.default_rng(SEED); pr = (p >= 0.5).astype(int); a = []
    for _ in range(n):
        b = rng.integers(0, len(y), len(y)); a.append((pr[b] == y[b]).mean())
    return np.percentile(a, [2.5, 97.5])

def show(tag, m, ci=None):
    s = (f"{tag:34s} acc {m['acc']*100:6.2f} | prec {m['prec']*100:6.2f} | sens {m['sens']*100:6.2f} | "
         f"spec {m['spec']*100:6.2f} | F1 {m['f1']*100:6.2f} | AUC {m['auc']:.4f}")
    if ci is not None: s += f" | acc 95%CI [{ci[0]*100:.2f}, {ci[1]*100:.2f}]"
    print(s)

def cached_run(key, Xtr, ytr, Xva, yva, Xte, lr):
    """Train once; store val/test predictions + history so a crash never costs a finished run."""
    f = f"{OUT_DIR}/run_{key}_{N}.npz"
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True); print("   (resumed finished run from cache)")
        return z["pv"], z["pt"], z["hist"].item(), float(z["secs"])
    model, hist, secs = train_rsae(Xtr, ytr, Xva, yva, lr)
    pv = model.predict(Xva, batch_size=256, verbose=0).ravel(); pt = model.predict(Xte, batch_size=256, verbose=0).ravel()
    np.savez(f, pv=pv, pt=pt, hist=np.array(hist, dtype=object), secs=secs)
    keras.backend.clear_session()
    return pv, pt, hist, secs

# ----------------------------- 8. EXPERIMENTS --------------------------------
RESULTS = {}
for pname, (tr, va, te) in SPLITS.items():
    print("\n" + "=" * 110 + f"\nPROTOCOL {pname}\n" + "=" * 110)
    sc = StandardScaler().fit(FUSED[tr])          # scaler fitted on TRAIN only (ASSUMED; paper silent)
    Xtr, Xva, Xte = sc.transform(FUSED[tr]), sc.transform(FUSED[va]), sc.transform(FUSED[te])
    ytr, yva, yte = labels[tr], labels[va], labels[te]
    runs = {}
    for lr in LRS:
        pv, pt_, hist, secs = cached_run(f"{pname[:1]}_lr{lr}", Xtr, ytr, Xva, yva, Xte, lr)
        runs[lr] = (pt_, hist, secs, metrics(yva, pv)["acc"])
        print(f"  lr={lr:<6} val acc={runs[lr][3]*100:.2f}% | final-epoch train acc={hist['accuracy'][-1]*100:.2f}% | {secs:.0f}s")
    best_lr = max(runs, key=lambda k: runs[k][3])        # model selection on VALIDATION only
    pt, hist, secs, _ = runs[best_lr]
    m = metrics(yte, pt); ci = boot_ci(yte, pt)
    print(f"\n  >> selected lr={best_lr} (by validation). Test results (final epoch, no test-based selection):")
    show("  MMFEDL-DPCOS (reproduced)", m, ci)
    print(f"     confusion matrix [[TN,FP],[FN,TP]] = {m['cm']}")
    print(f"     paper-style macro 'Average': acc {m['acc']*100:.2f} | prec {m['macro_prec']*100:.2f} | "
          f"sens {m['macro_sens']*100:.2f} | spec {m['macro_spec']*100:.2f} | F1 {m['macro_f1']*100:.2f}")
    print("     (macro sens == macro spec by construction; with balanced classes they also equal accuracy -> "
          "the paper's identical 98.68 columns are an artefact, not independent evidence)")
    RESULTS[pname] = {"selected_lr": best_lr, "test": m, "acc_ci95": list(map(float, ci)), "train_secs": secs}

    # baselines on the same fused features
    for nm, clf in [("LogReg (baseline)", LogisticRegression(max_iter=2000, C=0.1)),
                    ("SVC-RBF (baseline)", SVC(probability=False, C=1.0))]:
        clf.fit(Xtr, ytr)
        sc_te = clf.predict_proba(Xte)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(Xte)
        pb = (sc_te - sc_te.min()) / (sc_te.max() - sc_te.min() + 1e-9) if nm.startswith("SVC") else sc_te
        mb = metrics(yte, (clf.predict(Xte)).astype(float))
        mb["auc"] = roc_auc_score(yte, sc_te)
        show("  " + nm, mb); RESULTS[pname][nm] = {k: v for k, v in mb.items() if k != "cm"}

    # ablation (Table 5 style) - protocol B only to save time
    if RUN_ABLATION and pname.startswith("B"):
        print("\n  Ablation: RSAE on a single backbone vs. fusion (same split, lr =", best_lr, ")")
        for bk in BACKBONES:
            s2 = StandardScaler().fit(FEATS[bk][tr])
            a, b, c = (s2.transform(FEATS[bk][i]) for i in (tr, va, te))
            _, pt_a, _, _ = cached_run(f"{pname[:1]}_abl_{bk}_lr{best_lr}", a, ytr, b, yva, c, best_lr)
            mm = metrics(yte, pt_a)
            show("   RSAE + " + bk, mm); RESULTS[pname]["ablation_" + bk] = {k: v for k, v in mm.items() if k != "cm"}

    # curves
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].plot(hist["accuracy"], label="train"); ax[0].plot(hist["val_accuracy"], label="val"); ax[0].set_title(f"Accuracy - {pname}", fontsize=9); ax[0].legend()
    ax[1].plot(hist["loss"], label="train"); ax[1].plot(hist["val_loss"], label="val"); ax[1].set_title("Loss", fontsize=9); ax[1].legend()
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/curves_{pname[:1]}.png", dpi=120); plt.show()

with open(f"{OUT_DIR}/results_mmfedl_repro.json", "w") as f:
    json.dump(RESULTS, f, indent=2, default=float)
print("\nSaved:", f"{OUT_DIR}/results_mmfedl_repro.json", "and curves_*.png")
print("Compare A vs B: the accuracy gap is the leakage effect. Report B as the honest number.")
