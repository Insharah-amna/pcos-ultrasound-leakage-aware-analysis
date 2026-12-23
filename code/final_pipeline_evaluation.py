
# =============================================================================
# FINAL PIPELINE EVALUATION
#
# Model:
#   Frozen ImageNet EfficientNetV2B3 features + classifier.
#
# A) WITHIN-DATASET EVALUATION
#   - Logistic regression with C selected by nested group-aware inner CV.
#   - RSAE using the stable setting selected earlier:
#       learning rate = 1e-4, dropout = 0.2.
#   - Thumbnail, fan-geometry and brightness-histogram baselines.
#
# Protocol:
#   - Group-aware 5-fold CV.
#   - Three fold-shuffle seeds: 42, 43, 44.
#   - Two duplicate-cluster definitions: grp60 and grp80.
#   - Cluster-bootstrap 95% CIs for PCOSGen predictions.
#
# RSAE:
#   By default, RSAE runs only on grp60 with seed 42.
#   Set RSAE_ALL=True to run it across all configurations.
#
# B) EXTERNAL EVALUATION
#   - External dataset: Figshare.
#   - PCOSGen -> Figshare and Figshare -> PCOSGen.
#   - Removes test images with a detected near-duplicate in the
#     corresponding training dataset, using the configured hash threshold.
#   - Evaluates deep features and low-level baselines.
#   - PCOSGen test CIs use cluster bootstrap.
#   - Figshare test CIs use image-level bootstrap because group assignments
#     are not supplied in this script.
#
# Inputs:
#   - PCOSGen images and PCOSGen_PCO_visible_groups.csv
#   - PCOSGen EfficientNetV2B3 feature cache (if available)
#   - Figshare images and optional Figshare feature cache
#
# Outputs:
#   - final_pipeline_results.json
#   - figshare_effnet_<n>.npz (if features need to be extracted)
#
# GPU is required if EfficientNet features or RSAE training are needed.
# =============================================================================

import os
import glob
import json
import time
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.applications import EfficientNetV2B3

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIGURATION
# =============================================================================

GROUP_COLS = ["grp60", "grp80"]
SEEDS = [42, 43, 44]

RSAE_ALL = False
RUN_CV = True

RUN_EXTERNAL = True

PCOSGEN_DIR = Path(
    "/kaggle/input/datasets/momochan1/pcosgen-dataset"
)

FIGSHARE_DIR = Path(
    "/kaggle/input/datasets/momochan1/pcos-figshare-dataset/PCOS_figshare"
)

EXT_T = 40

OUT_DIR = "/kaggle/working"
IMG = 224

RS_LR = 1e-4
RS_DROP = 0.2
RS_BATCH = 32
RS_EPOCHS = 30

HIDDEN = [1024, 512, 256]
L1_ALPHA = 1e-6
PRE_EPOCHS = 5

CS = [0.001, 0.003, 0.01, 0.03, 0.1]

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)


def find(pat):
    return (
        glob.glob(f"{OUT_DIR}/{pat}")
        + glob.glob(f"/kaggle/input/**/{pat}", recursive=True)
    )


# =============================================================================
# A) PCOSGEN DATA
# =============================================================================

gcsv = find("PCOSGen_PCO_visible_groups.csv")

assert gcsv, "PCOSGen_PCO_visible_groups.csv not found."

dp = pd.read_csv(gcsv[0])

required_cols = ["file", "label"] + GROUP_COLS

for col in required_cols:
    assert col in dp.columns, f"Missing required CSV column: {col}"

y = dp["label"].values.astype(int)
N = len(y)

GRP = {
    c: dp[c].values
    for c in GROUP_COLS
}


# Resolve PCOSGen image paths.
# The CSV may contain full paths or only filenames.

p_files = dp["file"].astype(str).tolist()

if not all(os.path.exists(p) for p in p_files):

    assert "official_split" in dp.columns, (
        "PCOSGen CSV contains filenames rather than valid paths, "
        "but official_split is missing."
    )

    p_files = [
        str(
            PCOSGEN_DIR
            / str(split)
            / "images"
            / Path(filename).name
        )
        for filename, split in zip(
            dp["file"],
            dp["official_split"]
        )
    ]

missing = [
    p for p in p_files
    if not os.path.exists(p)
]

assert not missing, (
    f"{len(missing)} PCOSGen images not found. "
    f"Examples: {missing[:5]}"
)

assert set(np.unique(y)).issubset({0, 1}), (
    "Expected binary labels encoded as 0 and 1."
)

assert len(p_files) == N

print(
    f"PCOSGen N={N} | "
    f"positives {100 * y.mean():.1f}%"
)


# =============================================================================
# LOAD GRAYSCALE IMAGES FOR LOW-LEVEL BASELINES
# =============================================================================

def read_gray64(path):

    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if im is None:
        raise ValueError(f"Could not read image: {path}")

    return cv2.resize(
        im,
        (64, 64),
        interpolation=cv2.INTER_AREA
    )


Gp = np.stack([
    read_gray64(p)
    for p in p_files
])


# =============================================================================
# LOW-LEVEL BASELINES
# =============================================================================

def baselines(G):

    tiny = np.stack([
        cv2.resize(
            g,
            (16, 16),
            interpolation=cv2.INTER_AREA
        ).ravel() / 255.0
        for g in G
    ])

    geo = np.stack([
        cv2.resize(
            (g > 10).astype(np.float32),
            (16, 16),
            interpolation=cv2.INTER_AREA
        ).ravel()
        for g in G
    ])

    hist = np.stack([
        np.histogram(
            g,
            bins=32,
            range=(0, 255)
        )[0] / g.size
        for g in G
    ]).astype(np.float32)

    return {
        "16x16 thumbnail (floor)": tiny,
        "fan geometry only (floor)": geo,
        "brightness histogram only (floor)": hist
    }


BASE_P = baselines(Gp)


# =============================================================================
# LOAD OR EXTRACT PCOSGEN EFFICIENTNET FEATURES
# =============================================================================

pe = find(f"pcosgen_effnet_only_{N}.npz")
pf = find(f"pcosgen_feats_{N}.npz")


def extract_effnet(files):

    m = EfficientNetV2B3(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(IMG, IMG, 3)
    )

    out = []

    for i in range(0, len(files), 64):

        batch = []

        for p in files[i:i + 64]:

            im = cv2.imread(p, cv2.IMREAD_COLOR)

            if im is None:
                raise ValueError(f"Could not read image: {p}")

            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

            im = cv2.GaussianBlur(
                im,
                (5, 5),
                1.0
            )

            im = cv2.resize(
                im,
                (IMG, IMG),
                interpolation=cv2.INTER_AREA
            )

            batch.append(im)

        b = np.stack(batch)

        out.append(
            m.predict(
                b.astype("float32"),
                verbose=0
            )
        )

    return np.concatenate(out)


if pe:

    Xp = np.load(pe[0])["X"]

elif pf:

    Xp = np.load(
        pf[0],
        allow_pickle=True
    )["EfficientNetV2B3"]

else:

    print("PCOSGen feature cache not found. Extracting features...")

    Xp = extract_effnet(p_files)

    np.savez_compressed(
        f"{OUT_DIR}/pcosgen_effnet_only_{N}.npz",
        X=Xp
    )


assert len(Xp) == N, (
    f"PCOSGen feature/index mismatch: {len(Xp)} vs {N}."
)

print(
    f"EffNetV2B3 feature shape: {Xp.shape}"
)

# IMPORTANT:
# The feature cache must have been generated using the same image order
# as the rows in PCOSGen_PCO_visible_groups.csv.
# Matching row counts alone cannot verify row ordering.


# =============================================================================
# METRICS AND BOOTSTRAPPING
# =============================================================================

def prf(yy, p, thr=0.5):

    pr = (p >= thr).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        yy,
        pr,
        labels=[0, 1]
    ).ravel()

    return dict(
        bacc=(
            tp / max(tp + fn, 1)
            + tn / max(tn + fp, 1)
        ) / 2,

        auc=roc_auc_score(yy, p),

        prauc=average_precision_score(yy, p)
    )


def boot(yy, p, gg=None, B=300):

    rng = np.random.default_rng(0)

    s = []

    if gg is not None:

        ug = np.unique(gg)

        ix = {
            g: np.where(gg == g)[0]
            for g in ug
        }

    for _ in range(B):

        if gg is not None:

            ii = np.concatenate([
                ix[g]
                for g in rng.choice(
                    ug,
                    len(ug),
                    replace=True
                )
            ])

        else:

            ii = rng.integers(
                0,
                len(yy),
                len(yy)
            )

        if len(np.unique(yy[ii])) > 1:

            s.append(
                roc_auc_score(
                    yy[ii],
                    p[ii]
                )
            )

    return np.percentile(s, [2.5, 97.5])


# =============================================================================
# LOGISTIC REGRESSION
# =============================================================================

mk = lambda C: make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=500,
        C=C,
        class_weight="balanced"
    )
)


def lr_tuned(Xtr, ytr, gtr, Xte, seed):

    # Nested group-aware CV: choose C using inner folds.

    scores = {
        C: []
        for C in CS
    }

    for a, b in StratifiedGroupKFold(
        3,
        shuffle=True,
        random_state=seed
    ).split(Xtr, ytr, gtr):

        for C in CS:

            model = mk(C)

            model.fit(
                Xtr[a],
                ytr[a]
            )

            pred = model.predict_proba(
                Xtr[b]
            )[:, 1]

            scores[C].append(
                roc_auc_score(
                    ytr[b],
                    pred
                )
            )

    best_C = max(
        CS,
        key=lambda c: np.mean(scores[c])
    )

    model = mk(best_C)

    model.fit(
        Xtr,
        ytr
    )

    return (
        model.predict_proba(Xte)[:, 1],
        best_C
    )


# =============================================================================
# RSAE
# =============================================================================

def rsae(Xtr, ytr, Xte):

    tf.keras.utils.set_random_seed(42)

    scaler = StandardScaler().fit(Xtr)

    Xtr = scaler.transform(Xtr)
    Xte = scaler.transform(Xte)

    ws = []
    cur = Xtr

    # Layer-wise autoencoder pretraining

    for h in HIDDEN:

        inp = layers.Input((cur.shape[1],))

        enc = layers.Dense(
            h,
            activation="relu",
            kernel_regularizer=regularizers.l1(L1_ALPHA),
            name="enc"
        )(inp)

        ae = keras.Model(
            inp,
            layers.Dense(cur.shape[1])(
                layers.Dropout(RS_DROP)(enc)
            )
        )

        ae.compile(
            keras.optimizers.Adam(RS_LR),
            "mse"
        )

        ae.fit(
            cur,
            cur,
            epochs=PRE_EPOCHS,
            batch_size=RS_BATCH,
            verbose=0
        )

        ws.append(
            ae.get_layer("enc").get_weights()
        )

        cur = keras.Model(
            inp,
            enc
        ).predict(
            cur,
            batch_size=256,
            verbose=0
        )

        keras.backend.clear_session()

    # Build final classifier

    inp = layers.Input((Xtr.shape[1],))

    x = inp

    for i, h in enumerate(HIDDEN):

        x = layers.Dropout(RS_DROP)(
            layers.Dense(
                h,
                activation="relu",
                kernel_regularizer=regularizers.l1(L1_ALPHA),
                name=f"e{i}"
            )(x)
        )

    m = keras.Model(
        inp,
        layers.Dense(
            1,
            activation="sigmoid"
        )(x)
    )

    for i, w in enumerate(ws):

        m.get_layer(f"e{i}").set_weights(w)

    m.compile(
        keras.optimizers.Adam(RS_LR),
        "binary_crossentropy"
    )

    n0 = (ytr == 0).sum()
    n1 = (ytr == 1).sum()

    m.fit(
        Xtr,
        ytr,
        epochs=RS_EPOCHS,
        batch_size=RS_BATCH,
        verbose=0,
        class_weight={
            0: len(ytr) / (2 * n0),
            1: len(ytr) / (2 * n1)
        }
    )

    p = m.predict(
        Xte,
        batch_size=256,
        verbose=0
    ).ravel()

    keras.backend.clear_session()

    return p


# =============================================================================
# A) GROUP-AWARE CROSS-VALIDATION
# =============================================================================

RES = {}

t0 = time.time()

for gcol in (GROUP_COLS if RUN_CV else []):

    g = GRP[gcol]

    per_seed = {}
    first_oof = {}

    for si, seed in enumerate(SEEDS):

        names = [
            "EffNetV2B3 + LogReg (nested C)"
        ]

        if (
            RSAE_ALL
            or (gcol == GROUP_COLS[0] and si == 0)
        ):

            names.append(
                "EffNetV2B3 + RSAE (paper arch, stable lr)"
            )

        names += list(BASE_P)

        oof = {
            n: np.zeros(N)
            for n in names
        }

        Cs = []

        for tr, te in StratifiedGroupKFold(
            5,
            shuffle=True,
            random_state=seed
        ).split(y, y, g):

            assert not (
                set(g[tr]) & set(g[te])
            ), "Group leakage detected."

            # Nested logistic regression

            oof[names[0]][te], bc = lr_tuned(
                Xp[tr],
                y[tr],
                g[tr],
                Xp[te],
                seed
            )

            Cs.append(bc)

            # RSAE

            rsae_name = (
                "EffNetV2B3 + RSAE (paper arch, stable lr)"
            )

            if rsae_name in oof:

                oof[rsae_name][te] = rsae(
                    Xp[tr],
                    y[tr],
                    Xp[te]
                )

            # Low-level baselines

            for bn, BX in BASE_P.items():

                oof[bn][te] = (
                    mk(0.1)
                    .fit(BX[tr], y[tr])
                    .predict_proba(BX[te])[:, 1]
                )

        for n in names:

            per_seed.setdefault(
                n,
                []
            ).append(
                prf(y, oof[n])
            )

        if si == 0:

            first_oof = oof

        print(
            f"[{gcol}] seed {seed} done | "
            f"chosen C per fold {Cs} | "
            f"{time.time() - t0:.0f}s elapsed"
        )

    RES[gcol] = {}

    print(
        f"\n[A] GROUP-AWARE 5-fold CV on {gcol} | "
        f"{len(SEEDS)} fold-shuffle seeds | "
        f"chance: bal.acc 50, AUC 0.5, "
        f"PR-AUC {y.mean():.3f}"
    )

    for n, result_rows in per_seed.items():

        a = np.array([
            [
                r["bacc"],
                r["auc"],
                r["prauc"]
            ]
            for r in result_rows
        ])

        lo, hi = boot(
            y,
            first_oof[n],
            g
        )

        print(
            f"   {n:42s} "
            f"bal.acc {100*a[:,0].mean():5.1f} "
            f"±{100*a[:,0].std():.1f} | "
            f"AUC {a[:,1].mean():.3f} "
            f"±{a[:,1].std():.3f} "
            f"(CI seed1 [{lo:.3f},{hi:.3f}]) | "
            f"PR-AUC {a[:,2].mean():.3f}"
        )

        RES[gcol][n] = dict(
            bacc=a[:, 0].tolist(),
            auc=a[:, 1].tolist(),
            prauc=a[:, 2].tolist(),
            auc_ci_seed1=[
                float(lo),
                float(hi)
            ],
            n_seeds=len(result_rows)
        )


# =============================================================================
# B) EXTERNAL EVALUATION: FIGSHARE, OVERLAP REMOVED
# =============================================================================

if RUN_EXTERNAL:

    EXT = {}

    assert FIGSHARE_DIR.exists(), (
        f"Figshare directory not found: {FIGSHARE_DIR}"
    )

    def fig_label(path):

        s = (
            os.path.basename(os.path.dirname(path))
            .lower()
            .replace(" ", "")
            .replace("-", "")
            .replace("_", "")
        )

        if any(k in s for k in [
            "noninfect",
            "notinfect",
            "nonpcos",
            "notpcos",
            "normal",
            "healthy"
        ]):
            return 0

        if any(k in s for k in [
            "infect",
            "pcos"
        ]):
            return 1

        return None


    f_files = sorted(
        str(p)
        for p in FIGSHARE_DIR.rglob("*")
        if p.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".tif",
            ".tiff"
        }
    )

    lab = [
        fig_label(p)
        for p in f_files
    ]

    kp = [
        i
        for i, v in enumerate(lab)
        if v is not None
    ]

    f_files = [
        f_files[i]
        for i in kp
    ]

    fy = np.array([
        lab[i]
        for i in kp
    ]).astype(int)

    assert len(f_files) > 0, (
        "No labelled Figshare images found. "
        "Check the dataset folder structure and class-folder names."
    )

    assert len(np.unique(fy)) == 2, (
        "Figshare must contain both classes."
    )

    print(
        f"\nFigshare images: {len(f_files)} | "
        f"positives: {100 * fy.mean():.1f}%"
    )


    # -------------------------------------------------------------------------
    # LOAD OR EXTRACT FIGSHARE FEATURES
    # -------------------------------------------------------------------------

    fc = find(
        f"figshare_effnet_{len(f_files)}.npz"
    )

    if fc:

        zf = np.load(fc[0])

        Xf = zf["X"]
        Gf = zf["G"]

    else:

        print(
            "Figshare cache not found -> loading images and "
            "extracting features (roughly 10-20 min, saved for reuse)."
        )

        Gf = np.stack([
            read_gray64(p)
            for p in f_files
        ])

        Xf = extract_effnet(f_files)

        np.savez_compressed(
            f"{OUT_DIR}/figshare_effnet_{len(f_files)}.npz",
            X=Xf,
            G=Gf
        )

    assert len(Xf) == len(Gf) == len(f_files), (
        "Figshare feature cache, grayscale images and file list "
        "have different row counts."
    )

    # The Figshare cache must use the same sorted file order as f_files.

    BASE_F = baselines(Gf)


    # -------------------------------------------------------------------------
    # ORIENTATION-INVARIANT 256-BIT HASH OVERLAP
    # -------------------------------------------------------------------------

    def dh256(g):

        s = cv2.resize(
            g,
            (17, 16),
            interpolation=cv2.INTER_AREA
        )

        return (
            s[:, 1:] > s[:, :-1]
        ).ravel().astype(np.float32)


    ham = lambda A, B: (
        A.sum(1)[:, None]
        + B.sum(1)[None, :]
        - 2 * (A @ B.T)
    )


    Hf = np.stack([
        dh256(g)
        for g in Gf
    ])

    D = None

    for k in range(8):

        f = (
            Gp
            if k < 4
            else Gp[:, :, ::-1]
        )

        Hp = np.stack([
            dh256(
                np.ascontiguousarray(x)
            )
            for x in np.rot90(
                f,
                k % 4,
                axes=(1, 2)
            )
        ])

        Dk = ham(Hf, Hp)

        D = (
            Dk
            if D is None
            else np.minimum(D, Dk)
        )

    # Keep images whose nearest cross-dataset match is beyond EXT_T.

    keepF = D.min(axis=1) > EXT_T
    keepP = D.min(axis=0) > EXT_T

    del D

    assert keepF.any(), (
        "No Figshare images remain after overlap removal. "
        "Check EXT_T."
    )

    assert keepP.any(), (
        "No PCOSGen images remain after overlap removal. "
        "Check EXT_T."
    )

    gmain = GRP[GROUP_COLS[0]]

    print(
        f"\n[B] EXTERNAL, OVERLAP REMOVED (> {EXT_T} bits): "
        f"Figshare test n={keepF.sum()} "
        f"(pos {100 * fy[keepF].mean():.1f}%) | "
        f"PCOSGen test n={keepP.sum()} "
        f"(pos {100 * y[keepP].mean():.1f}%)"
    )

    print(
        "NOTE: Figshare labels are source-confounded and may "
        "represent a different label definition from "
        "'polycystic visible'. Interpret transfer as diagnostic."
    )


    # -------------------------------------------------------------------------
    # X1: PCOSGEN -> FIGSHARE
    # -------------------------------------------------------------------------

    pX1, _ = lr_tuned(
        Xp,
        y,
        gmain,
        Xf[keepF],
        42
    )

    x1_models = [
        (
            "X1 EffNetV2B3 LogReg: PCOSGen -> Figshare",
            pX1,
            fy[keepF],
            None
        )
    ]

    for bn in BASE_P:

        pp = (
            mk(0.1)
            .fit(BASE_P[bn], y)
            .predict_proba(BASE_F[bn][keepF])[:, 1]
        )

        x1_models.append(
            (
                f"X1 {bn}: PCOSGen -> Figshare",
                pp,
                fy[keepF],
                None
            )
        )

    for nm, pp, yy, gg in x1_models:

        lo, hi = boot(
            yy,
            pp,
            gg
        )

        print(
            f"   {nm:60s} "
            f"AUC {roc_auc_score(yy, pp):.3f} "
            f"[{lo:.3f},{hi:.3f}]"
        )


    # -------------------------------------------------------------------------
    # X2: FIGSHARE -> PCOSGEN
    # -------------------------------------------------------------------------

    pX2 = (
        mk(0.01)
        .fit(Xf, fy)
        .predict_proba(Xp[keepP])[:, 1]
    )

    x2_models = [
        (
            "X2 EffNetV2B3 LogReg: Figshare -> PCOSGen",
            pX2
        )
    ]

    for bn in BASE_F:

        pp = (
            mk(0.1)
            .fit(BASE_F[bn], fy)
            .predict_proba(BASE_P[bn][keepP])[:, 1]
        )

        x2_models.append(
            (
                f"X2 {bn}: Figshare -> PCOSGen",
                pp
            )
        )

    for nm, pp in x2_models:

        lo, hi = boot(
            y[keepP],
            pp,
            gmain[keepP]
        )

        print(
            f"   {nm:60s} "
            f"AUC {roc_auc_score(y[keepP], pp):.3f} "
            f"[{lo:.3f},{hi:.3f}]"
        )

    print(
        "If the low-level baselines transfer about as well as "
        "the deep model, transfer is not evidence of ovarian content."
    )


# =============================================================================
# SAVE RESULTS
# =============================================================================

with open(
    f"{OUT_DIR}/final_pipeline_results.json",
    "w"
) as fh:

    json.dump(
        RES,
        fh,
        indent=2,
        default=float
    )

print(
    f"\nSaved {OUT_DIR}/final_pipeline_results.json | "
    f"total {time.time() - t0:.0f}s"
)
