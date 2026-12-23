# =============================================================================
# DATASET INTEGRITY AUDIT
#
# A reusable audit for ultrasound image datasets.
#
# A1: Detect exact and near-duplicate images and report group sizes.
# A2: Identify duplicate groups containing conflicting class labels.
# A3: Evaluate metadata-only and low-resolution image shortcuts using
#     group-aware cross-validation.
# A4: Measure near-duplicate overlap between official train/test splits.
# A5: Check image overlap with configured reference datasets.
#
# Two-phase execution:
#   INSPECT_ONLY=True  -> inspect dataset folders and label files.
#   INSPECT_ONLY=False -> run the configured integrity audit.
#
# Outputs:
#   - audit_<NAME>.json
#
# Requires: correctly configured dataset paths and label mapping.
# =============================================================================
import os, json, hashlib, warnings
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, cv2
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
warnings.filterwarnings("ignore")

# ------------------------------ CONFIG ---------------------------------------
NAME         = "PCOSGen"
DATASET_DIR  = "/kaggle/input/datasets/momochan1/pcosgen-dataset"
INSPECT_ONLY = True                                       # <-- run once True, then False
# Label source: leave LABEL_CSV=None to use folder names; otherwise fill the 4 fields
LABEL_CSV, FILE_COL, LABEL_COL = None, None, None         # e.g. "/kaggle/input/.../labels.csv", "imagePath", "Healthy"
LABEL_MAP    = None                                       # e.g. {"normal": 0, "abnormal": 1}  (1 = positive/PCOS-side class)
REFERENCE_DIRS = {
    "Figshare": "/kaggle/input/datasets/momochan1/pcos-figshare-dataset/PCOS_figshare"
}
THRESHOLDS, GROUP_T, SEED, MAX_REF = [0, 2, 4, 6, 10], 4, 42, None
OUT_DIR = "/kaggle/working"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def list_images(root):
    return sorted(str(p) for p in Path(root).rglob("*") if p.suffix.lower() in EXT)

# ------------------------------ PHASE 1: INSPECT -----------------------------
files = list_images(DATASET_DIR)
print(f"{NAME}: {len(files)} image files under {DATASET_DIR}")
print("extensions:", dict(Counter(Path(f).suffix.lower() for f in files)))
print("top folders (parent name -> count):", Counter(Path(f).parent.name for f in files).most_common(10))
tables = [str(p) for p in Path(DATASET_DIR).rglob("*") if p.suffix.lower() in {".csv", ".xlsx", ".xls"}]
for t in tables[:6]:
    try:
        df = pd.read_csv(t) if t.endswith(".csv") else pd.read_excel(t)
    except Exception as e:
        print("could not read", t, e); continue
    print(f"\nTABLE {t} shape={df.shape}\ncolumns={list(df.columns)}\n{df.head(3).to_string()}")
    for c in df.columns:
        if df[c].nunique() <= 10: print(f"  values of '{c}':", df[c].value_counts().to_dict())
if INSPECT_ONLY:
    raise SystemExit("\nInspect done. Set LABEL_* / LABEL_MAP if labels are in a table, set INSPECT_ONLY=False, run again.")

# ------------------------------ LABELS ---------------------------------------
def folder_label(p):
    s = Path(p).parent.name.lower().replace(" ", "").replace("-", "").replace("_", "")
    if any(k in s for k in ["unhealthy", "abnormal", "pco", "infect", "cyst"]) and not any(k in s for k in ["noninfect", "notinfect", "nonpco"]): return 1
    if any(k in s for k in ["healthy", "normal", "noninfect", "notinfect"]): return 0
    return None

tag_of = lambda p: "test" if "test" in p.lower() else ("train" if "train" in p.lower() else "?")
if LABEL_CSV:
    lab = {}
    for lf in ([LABEL_CSV] if isinstance(LABEL_CSV, str) else LABEL_CSV):      # one file, or a list (train + test files)
        df = pd.read_csv(lf) if lf.endswith(".csv") else pd.read_excel(lf)
        for _, r in df.iterrows():
            v = LABEL_MAP.get(str(r[LABEL_COL]).strip().lower(), LABEL_MAP.get(r[LABEL_COL]))
            lab[(tag_of(lf), os.path.basename(str(r[FILE_COL])))] = v          # keyed by split to avoid name collisions
    ys = [lab.get((tag_of(f), os.path.basename(f))) for f in files]
    print(f"label rows read: {len(lab)} | images matched: {sum(v is not None for v in ys)}/{len(files)}")
else:
    ys = [folder_label(f) for f in files]
LABELED = any(v is not None for v in ys)
if LABELED:
    keep = [i for i, v in enumerate(ys) if v is not None]
    files = [files[i] for i in keep]; y = np.array([ys[i] for i in keep]).astype(int)
    assert len(set(y)) == 2, "Need both classes - fix label config."
else:
    print("\nWARNING: no labels found -> running LABEL-FREE tests only (A1 duplicates, A4 split leakage, A5 overlap).")
    y = np.zeros(len(files), int)
split_tag = np.array(["test" if "test" in f.lower() else ("train" if "train" in f.lower() else "?") for f in files])
print(f"\nImages: {len(files)} | labelled: {LABELED} | class0={np.sum(y==0)} class1={np.sum(y==1)} | split tags: {dict(Counter(split_tag))}")

# ------------------------------ FEATURES -------------------------------------
def dh(g):
    g = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).ravel().astype(np.float32)

def load_all(fs):
    n = len(fs); G = np.zeros((n, 16, 16), np.uint8); meta = np.zeros((n, 6)); md5 = []; hist = np.zeros((n, 32), np.float32)
    for i, p in enumerate(fs):
        raw = open(p, "rb").read(); md5.append(hashlib.md5(raw).hexdigest())
        try:
            with Image.open(p) as im: w, h = im.size; fmt = im.format
        except Exception: w = h = 1; fmt = "?"
        g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if g is None: g = np.zeros((16, 16), np.uint8)
        G[i] = cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA)
        hist[i] = np.histogram(g, bins=32, range=(0, 255))[0] / max(g.size, 1)
        meta[i] = [w, h, len(raw), w / h, float(fmt == "JPEG"), len(raw) / (w * h)]
    return G, meta, np.array(md5), hist

def dihedral_hashes(G):
    out = []
    for k in range(8):
        f = G if k < 4 else G[:, :, ::-1]
        r = np.rot90(f, k % 4, axes=(1, 2))
        out.append(np.stack([dh(np.ascontiguousarray(x)) for x in r]))
    return out

ham = lambda A, B: A.sum(1)[:, None] + B.sum(1)[None, :] - 2 * (A @ B.T)
G, meta, md5, hist = load_all(files)
HS = dihedral_hashes(G); H0 = HS[0]
Dmin = ham(H0, H0)
for k in range(1, 8): Dmin = np.minimum(Dmin, ham(H0, HS[k]))
np.fill_diagonal(Dmin, 99)
R = {"name": NAME, "n": len(files), "class_counts": [int((y == 0).sum()), int((y == 1).sum())]}

# ------------------------------ A1/A2 DUPLICATES -----------------------------
ex_share = float(np.mean(pd.Series(md5).duplicated(keep=False)))
print(f"\n[A1] exact byte-duplicate images: {100*ex_share:.1f}%  (unique files: {len(set(md5))}/{len(md5)})")
R["exact_dup_pct"] = 100 * ex_share; R["near_dup"] = {}
print("[A1] near-duplicates (flip/rotation-invariant dHash), by Hamming threshold:")
for T in THRESHOLDS:
    sh = float(np.mean((Dmin <= T).any(1)))
    ng, gr = connected_components(csr_matrix(Dmin <= T), directed=False)
    big = int(np.bincount(gr).max()); mixed = sum(len(set(y[gr == g])) > 1 for g in range(ng) if (gr == g).sum() > 1)
    print(f"   T<={T:<2}: {100*sh:5.1f}% images have a twin | groups {ng:5d} | largest {big:5d} | mixed-label groups {mixed}")
    R["near_dup"][T] = dict(pct=100 * sh, groups=int(ng), largest=big, mixed=int(mixed))
ng, groups = connected_components(csr_matrix(Dmin <= GROUP_T), directed=False)
print(f"[A2] grouping used for CV: T<={GROUP_T} -> {ng} groups, largest = {np.bincount(groups).max()} ({100*np.bincount(groups).max()/len(y):.1f}% of data)")

# ------------------------------ A3 SHORTCUT TESTS ----------------------------
def gcv(X, make):
    p = np.zeros(len(y)); n_sp = min(5, int(np.bincount(y).min()), ng)
    for tr, te in StratifiedGroupKFold(n_sp, shuffle=True, random_state=SEED).split(X, y, groups):
        p[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p
def rep(tag, p):
    pr = (p >= 0.5).astype(int)
    print(f"   {tag:44s} acc {100*accuracy_score(y,pr):5.1f} | balanced acc {100*balanced_accuracy_score(y,pr):5.1f} | AUC {roc_auc_score(y,p):.3f}")
    return dict(acc=accuracy_score(y, pr), bacc=balanced_accuracy_score(y, pr), auc=roc_auc_score(y, p))
if LABELED:
    print(f"\n[A3] shortcut tests, group-aware CV | chance: majority acc {100*max(np.mean(y), 1-np.mean(y)):.1f}, balanced acc 50.0, AUC 0.5")
    rf = lambda: RandomForestClassifier(300, random_state=SEED, n_jobs=-1, class_weight="balanced")
    T2 = np.hstack([G.reshape(len(G), -1) / 255.0, hist])
    R["shortcut"] = {
        "metadata_RF": rep("metadata only (size/file size/format) RF", gcv(meta, rf)),
        "tiny_LR": rep("16x16 pixels+hist LogReg", gcv(T2, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1, class_weight="balanced")))),
        "tiny_RF": rep("16x16 pixels+hist RF", gcv(T2, rf)),
    }
    print("   Interpretation: balanced acc / AUC clearly above chance from METADATA = source shortcut; from 16x16 pixels = style/source cue.")
    print("   Each dataset must stay near chance here, or be used only with cross-source evaluation + source-matched classes.")
else:
    print("\n[A3] skipped (needs labels).")

# ------------------------------ A4 OFFICIAL SPLIT LEAKAGE --------------------
if {"train", "test"} <= set(split_tag):
    tr, te = split_tag == "train", split_tag == "test"
    D = Dmin[np.ix_(te, tr)].min(1)
    print(f"\n[A4] official split: test images with a near-dup in TRAIN: " + " | ".join(f"T<={T}: {100*np.mean(D<=T):.1f}%" for T in THRESHOLDS))
    R["official_split_leak"] = {T: float(100 * np.mean(D <= T)) for T in THRESHOLDS}
    print(f"     exact-byte overlap train/test: {len(set(md5[tr]) & set(md5[te]))} files")
else:
    print("\n[A4] no 'train'/'test' split tags found in paths - skipped.")
del Dmin

# ------------------------------ A5 CROSS-DATASET OVERLAP ---------------------
for rname, rdir in REFERENCE_DIRS.items():
    rf_files = list_images(rdir)[:MAX_REF]
    Gr, _, md5r, _ = load_all(rf_files); Hr = dihedral_hashes(Gr)[0]
    D = ham(H0, Hr)
    for k in range(1, 8): D = np.minimum(D, ham(HS[k], Hr))
    print(f"\n[A5] vs {rname} ({len(rf_files)} imgs): exact-byte overlap {len(set(md5) & set(md5r))} | "
          + " | ".join(f"{NAME} imgs w/ twin in {rname} T<={T}: {100*np.mean((D.min(1)<=T)):.1f}%" for T in (0, 4, 6)))
    R[f"overlap_{rname}"] = {T: float(100 * np.mean(D.min(1) <= T)) for T in (0, 4, 6)}
    del D

with open(f"{OUT_DIR}/audit_{NAME}.json", "w") as f: json.dump(R, f, indent=2, default=float)
print(f"\nSaved {OUT_DIR}/audit_{NAME}.json")
