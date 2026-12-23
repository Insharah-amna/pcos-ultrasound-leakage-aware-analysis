
# =============================================================================
# FOLLOW-UP ANALYSIS: BACKBONE FUSION AND RSAE OPTIMISATION
#
# Part 1: Per-backbone vs fused linear probes
#   - Logistic regression with class-balanced weights.
#   - Group-aware 5-fold cross-validation.
#   - Individual EfficientNet/CNN backbone features compared with fused
#     features from all five backbones.
#   - Cluster-bootstrap 95% confidence intervals.
#
# Part 2: RSAE optimisation diagnostic
#   - Investigates whether RSAE underperformance is related to optimisation.
#   - Hyperparameters selected using one inner group-aware validation fold
#     within outer fold 1.
#   - The outer test fold is not used for hyperparameter selection.
#   - The selected configuration is evaluated once on the outer test fold.
#
# RSAE settings:
#   Hidden layers:       1024, 512, 256
#   L1 regularisation:   1e-6
#   Pretraining epochs:  5
#   Sweep epochs:        20
#
# Inputs:
#   - PCOSGen_PCO_visible_groups.csv
#   - pcosgen_feats_<N>.npz
#
# Outputs:
#   - T_followup_linear_probes.csv
#   - T_followup_rsae_sweep.csv
#   - T_followup_rsae_outer_test.csv
#
# Requires:
#   - Same PCOSGen feature cache and groups CSV used in the main analysis.
#   - TensorFlow and scikit-learn.
#   - GPU recommended for RSAE training.
#
# IMPORTANT:
#   The RSAE hyperparameter search uses one inner validation fold only.
#   The outer test result is a single-fold diagnostic, not a full
#   cross-validation estimate.
# =============================================================================

import os
import glob
import time
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers, regularizers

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

GROUP_COL = "grp60"
SEED = 42
OUT_DIR = "/kaggle/working"

HIDDEN = [1024, 512, 256]
L1_ALPHA = 1e-6
PRETRAIN_EPOCHS = 5

SWEEP_EPOCHS = 20

BACKBONES = [
    "InceptionResNetV2",
    "EfficientNetV2B3",
    "VGG16",
    "ResNet50",
    "InceptionV3"
]

BACKBONE_CSV = f"{OUT_DIR}/T_followup_linear_probes.csv"
SWEEP_CSV = f"{OUT_DIR}/T_followup_rsae_sweep.csv"
TEST_CSV = f"{OUT_DIR}/T_followup_rsae_outer_test.csv"


# =============================================================================
# LOAD FEATURE CACHE AND GROUPS CSV
# =============================================================================

gcsv = (
    glob.glob(
        "/kaggle/input/**/PCOSGen_PCO_visible_groups.csv",
        recursive=True
    )
    + glob.glob(
        f"{OUT_DIR}/PCOSGen_PCO_visible_groups.csv"
    )
)

assert gcsv, (
    "PCOSGen_PCO_visible_groups.csv not found."
)

df = pd.read_csv(gcsv[0])

assert "label" in df.columns, (
    "The groups CSV must contain a label column."
)

assert GROUP_COL in df.columns, (
    f"Missing group column: {GROUP_COL}"
)

y = df["label"].values.astype(int)
groups = df[GROUP_COL].values

N = len(y)

assert set(np.unique(y)).issubset({0, 1}), (
    "Expected binary labels encoded as 0 and 1."
)

fcache = glob.glob(
    f"{OUT_DIR}/pcosgen_feats_{N}.npz"
)

assert fcache, (
    "Feature cache missing - run pcosgen_grouped_evaluation.py first."
)

with np.load(
    fcache[0],
    allow_pickle=True
) as z:

    missing_keys = [
        k for k in BACKBONES
        if k not in z.files
    ]

    assert not missing_keys, (
        f"Missing backbone features in cache: {missing_keys}"
    )

    FE = {
        k: z[k]
        for k in BACKBONES
    }


# Verify feature-cache row counts

for name, X in FE.items():

    assert len(X) == N, (
        f"{name}: feature/index mismatch "
        f"({len(X)} vs {N})."
    )


# Verify feature arrays have compatible dimensions

for name, X in FE.items():

    assert X.ndim == 2, (
        f"{name} features should be a 2D array."
    )


# Fused representation: concatenate all five backbone features

FE["FUSED (all 5)"] = np.concatenate(
    [FE[k] for k in BACKBONES],
    axis=1
)

print(f"Loaded PCOSGen N={N}")
print(f"Group column: {GROUP_COL}")
print(f"Number of groups: {len(np.unique(groups))}")

print("\nFeature dimensions:")

for name, X in FE.items():
    print(f"   {name:25s} {X.shape}")


# IMPORTANT:
# The feature cache must have been generated using the same row order
# as the groups CSV. Matching row counts alone cannot verify row ordering.


# =============================================================================
# METRICS
# =============================================================================

def prf(yy, p, thr=0.5):

    pr = (p >= thr).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        yy,
        pr,
        labels=[0, 1]
    ).ravel()

    se = tp / max(tp + fn, 1)
    sp = tn / max(tn + fp, 1)

    return dict(
        bacc=(se + sp) / 2,
        sens=se,
        spec=sp,
        auc=roc_auc_score(yy, p),
        prauc=average_precision_score(yy, p),
        pos=float(pr.mean())
    )


# =============================================================================
# GROUP-BOOTSTRAP CONFIDENCE INTERVALS
# =============================================================================

def boot_ci(yy, p, gg, B=300):

    rng = np.random.default_rng(SEED)

    ug = np.unique(gg)

    ix = {
        g: np.where(gg == g)[0]
        for g in ug
    }

    s = []

    for _ in range(B):

        ii = np.concatenate([
            ix[g]
            for g in rng.choice(
                ug,
                len(ug),
                replace=True
            )
        ])

        if len(np.unique(yy[ii])) > 1:

            s.append([
                prf(yy[ii], p[ii])["bacc"],
                roc_auc_score(yy[ii], p[ii])
            ])

    assert s, "Could not calculate bootstrap confidence intervals."

    return np.percentile(
        s,
        [2.5, 97.5],
        axis=0
    )


# =============================================================================
# OUTER GROUP-AWARE FOLDS
# =============================================================================

folds = list(
    StratifiedGroupKFold(
        5,
        shuffle=True,
        random_state=SEED
    ).split(y, y, groups)
)

print(
    f"\nCreated {len(folds)} group-aware outer folds "
    f"using seed {SEED}."
)


# =============================================================================
# PART 1: PER-BACKBONE VS FUSED LINEAR PROBES
# =============================================================================

print(
    f"\n[1] Linear probes (LogReg, class-balanced), "
    f"group-aware 5-fold CV on {GROUP_COL}"
)

print(
    f"    Chance AUC 0.5 | PR-AUC {y.mean():.3f}"
)

probe_oof = {}
probe_rows = []

for nm, X in FE.items():

    p = np.zeros(N)

    for tr, te in folds:

        assert not (
            set(groups[tr]) & set(groups[te])
        ), "Group leakage detected in outer fold."

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=500,
                C=0.01,
                class_weight="balanced"
            )
        )

        model.fit(
            X[tr],
            y[tr]
        )

        p[te] = model.predict_proba(
            X[te]
        )[:, 1]

    m = prf(y, p)

    lo, hi = boot_ci(
        y,
        p,
        groups
    )

    probe_oof[nm] = p

    probe_rows.append(
        dict(
            model=nm,
            dimension=X.shape[1],
            balanced_accuracy=m["bacc"],
            bacc_ci_low=lo[0],
            bacc_ci_high=hi[0],
            sensitivity=m["sens"],
            specificity=m["spec"],
            AUC=m["auc"],
            AUC_ci_low=lo[1],
            AUC_ci_high=hi[1],
            PR_AUC=m["prauc"],
            predicted_positive_rate=m["pos"]
        )
    )

    print(
        f"   {nm:25s} "
        f"dim {X.shape[1]:5d} | "
        f"bal.acc {100*m['bacc']:5.1f} "
        f"[{100*lo[0]:.1f},{100*hi[0]:.1f}] | "
        f"AUC {m['auc']:.3f} "
        f"[{lo[1]:.3f},{hi[1]:.3f}] | "
        f"PR-AUC {m['prauc']:.3f}"
    )


pd.DataFrame(probe_rows).to_csv(
    BACKBONE_CSV,
    index=False
)

print("\nSaved:", BACKBONE_CSV)


# =============================================================================
# PART 2: RSAE DIAGNOSTIC
# =============================================================================

def rsae_run(
    Xtr,
    ytr,
    Xevs,
    lr,
    drop,
    batch,
    epochs
):

    tf.keras.utils.set_random_seed(SEED)

    ws = []
    cur = Xtr

    # -------------------------------------------------------------------------
    # Greedy layer-wise sparse autoencoder pretraining
    # -------------------------------------------------------------------------

    for h in HIDDEN:

        inp = layers.Input(
            (cur.shape[1],)
        )

        enc = layers.Dense(
            h,
            activation="relu",
            kernel_regularizer=regularizers.l1(L1_ALPHA),
            name="enc"
        )(inp)

        ae = keras.Model(
            inp,
            layers.Dense(
                cur.shape[1]
            )(
                layers.Dropout(drop)(enc)
            )
        )

        ae.compile(
            keras.optimizers.Adam(lr),
            "mse"
        )

        ae.fit(
            cur,
            cur,
            epochs=PRETRAIN_EPOCHS,
            batch_size=batch,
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

    # -------------------------------------------------------------------------
    # Build final RSAE classifier
    # -------------------------------------------------------------------------

    inp = layers.Input(
        (Xtr.shape[1],)
    )

    x = inp

    for i, h in enumerate(HIDDEN):

        x = layers.Dropout(drop)(
            layers.Dense(
                h,
                activation="relu",
                kernel_regularizer=regularizers.l1(L1_ALPHA),
                name=f"enc{i}"
            )(x)
        )

    mdl = keras.Model(
        inp,
        layers.Dense(
            1,
            activation="sigmoid"
        )(x)
    )

    for i, w in enumerate(ws):

        mdl.get_layer(
            f"enc{i}"
        ).set_weights(w)

    mdl.compile(
        keras.optimizers.Adam(lr),
        "binary_crossentropy"
    )

    n0 = (ytr == 0).sum()
    n1 = (ytr == 1).sum()

    mdl.fit(
        Xtr,
        ytr,
        epochs=epochs,
        batch_size=batch,
        verbose=0,
        class_weight={
            0: len(ytr) / (2 * n0),
            1: len(ytr) / (2 * n1)
        }
    )

    out = [
        mdl.predict(
            X,
            batch_size=256,
            verbose=0
        ).ravel()
        for X in Xevs
    ]

    keras.backend.clear_session()

    return out, mdl_history_loss_placeholder if False else []


# =============================================================================
# OUTER FOLD 1: INNER VALIDATION SPLIT
# =============================================================================

tr_o, te_o = folds[0]

assert not (
    set(groups[tr_o]) & set(groups[te_o])
), "Outer train/test group overlap detected."


# One inner validation fold from the outer training data

inner = list(
    StratifiedGroupKFold(
        7,
        shuffle=True,
        random_state=SEED
    ).split(
        y[tr_o],
        y[tr_o],
        groups[tr_o]
    )
)

assert len(inner) > 0, (
    "Could not create inner group-aware validation folds."
)

itr = tr_o[inner[0][0]]
iva = tr_o[inner[0][1]]

assert not (
    set(groups[itr]) & set(groups[iva])
), "Inner train/validation group overlap detected."

assert not (
    set(groups[tr_o]) & set(groups[te_o])
), "Outer test groups must remain separate."


# Use fused features for RSAE

F = FE["FUSED (all 5)"]


# Fit scaler on inner training data only

sc = StandardScaler().fit(F[itr])

Xi = sc.transform(F[itr])
Xv = sc.transform(F[iva])


# =============================================================================
# RSAE HYPERPARAMETER GRID
# =============================================================================

GRID = [
    (lr, dr, 32)
    for lr in (0.01, 0.001, 0.0001)
    for dr in (0.5, 0.2)
] + [
    (0.01, 0.5, 5),
    (0.001, 0.5, 5)
]


print(
    f"\n[2] RSAE diagnostic on outer fold 1 | "
    f"inner train {len(itr)} / "
    f"inner validation {len(iva)} | "
    f"{SWEEP_EPOCHS} epochs per run"
)

print(
    "    Hyperparameter selection uses INNER validation only."
)

print(
    "    pos% = share predicted positive at 0.5; "
    "near 100% or 0% can indicate collapse."
)


# =============================================================================
# RUN INNER VALIDATION SWEEP
# =============================================================================

rows = []

for lr, dr, bs in GRID:

    t0 = time.time()

    # Capture training loss using the returned model history.
    # See rsae_run_with_loss below.

    def rsae_run_with_loss(
        Xtr,
        ytr,
        Xevs,
        lr,
        drop,
        batch,
        epochs
    ):

        tf.keras.utils.set_random_seed(SEED)

        ws = []
        cur = Xtr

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
                    layers.Dropout(drop)(enc)
                )
            )

            ae.compile(
                keras.optimizers.Adam(lr),
                "mse"
            )

            ae.fit(
                cur,
                cur,
                epochs=PRETRAIN_EPOCHS,
                batch_size=batch,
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

        inp = layers.Input((Xtr.shape[1],))
        x = inp

        for i, h in enumerate(HIDDEN):

            x = layers.Dropout(drop)(
                layers.Dense(
                    h,
                    activation="relu",
                    kernel_regularizer=regularizers.l1(L1_ALPHA),
                    name=f"enc{i}"
                )(x)
            )

        mdl = keras.Model(
            inp,
            layers.Dense(1, activation="sigmoid")(x)
        )

        for i, w in enumerate(ws):
            mdl.get_layer(f"enc{i}").set_weights(w)

        mdl.compile(
            keras.optimizers.Adam(lr),
            "binary_crossentropy"
        )

        n0 = (ytr == 0).sum()
        n1 = (ytr == 1).sum()

        hist = mdl.fit(
            Xtr,
            ytr,
            epochs=epochs,
            batch_size=batch,
            verbose=0,
            class_weight={
                0: len(ytr) / (2 * n0),
                1: len(ytr) / (2 * n1)
            }
        )

        out = [
            mdl.predict(
                X,
                batch_size=256,
                verbose=0
            ).ravel()
            for X in Xevs
        ]

        loss = hist.history["loss"]

        keras.backend.clear_session()

        return out, loss


    (pv, ptr), loss = rsae_run_with_loss(
        Xi,
        y[itr],
        [Xv, Xi],
        lr,
        dr,
        bs,
        SWEEP_EPOCHS
    )

    mv = prf(y[iva], pv)
    mt = prf(y[itr], ptr)

    rows.append(
        dict(
            learning_rate=lr,
            dropout=dr,
            batch_size=bs,
            train_AUC=mt["auc"],
            validation_AUC=mv["auc"],
            validation_balanced_accuracy=mv["bacc"],
            validation_PR_AUC=mv["prauc"],
            validation_predicted_positive_rate=mv["pos"],
            final_loss=loss[-1]
        )
    )

    print(
        f"   lr={lr:<7} "
        f"drop={dr} "
        f"batch={bs:<2} | "
        f"train AUC {mt['auc']:.3f} | "
        f"VAL AUC {mv['auc']:.3f} "
        f"bal.acc {100*mv['bacc']:5.1f} "
        f"pos% {100*mv['pos']:5.1f} | "
        f"final loss {loss[-1]:.3f} | "
        f"{time.time()-t0:.0f}s"
    )


# =============================================================================
# SELECT BEST CONFIGURATION USING INNER VALIDATION ONLY
# =============================================================================

T_SWEEP = pd.DataFrame(rows)

T_SWEEP.to_csv(
    SWEEP_CSV,
    index=False
)

best_idx = T_SWEEP["validation_AUC"].idxmax()

best = T_SWEEP.loc[best_idx]

blr = float(best["learning_rate"])
bdr = float(best["dropout"])
bbs = int(best["batch_size"])

print(
    f"\nSelected on inner validation: "
    f"lr={blr}, dropout={bdr}, batch={bbs} "
    f"(validation AUC {best['validation_AUC']:.3f})"
)

print("\nSaved:", SWEEP_CSV)


# =============================================================================
# FINAL EVALUATION ON UNTOUCHED OUTER TEST FOLD
# =============================================================================

sc2 = StandardScaler().fit(
    F[tr_o]
)

Xtr_outer = sc2.transform(F[tr_o])
Xte_outer = sc2.transform(F[te_o])

(pt,), _ = rsae_run_with_loss(
    Xtr_outer,
    y[tr_o],
    [Xte_outer],
    blr,
    bdr,
    bbs,
    SWEEP_EPOCHS
)

mt = prf(
    y[te_o],
    pt
)

lp = prf(
    y[te_o],
    probe_oof["FUSED (all 5)"][te_o]
)

print(
    f"\nOuter fold-1 TEST: tuned RSAE | "
    f"AUC {mt['auc']:.3f} | "
    f"bal.acc {100*mt['bacc']:.1f} | "
    f"PR-AUC {mt['prauc']:.3f}"
)

print(
    f"Outer fold-1 TEST: linear probe | "
    f"AUC {lp['auc']:.3f} | "
    f"bal.acc {100*lp['bacc']:.1f} | "
    f"PR-AUC {lp['prauc']:.3f}"
)


# =============================================================================
# SAVE OUTER TEST COMPARISON
# =============================================================================

T_TEST = pd.DataFrame([
    {
        "model": "Tuned RSAE",
        "AUC": mt["auc"],
        "balanced_accuracy": mt["bacc"],
        "sensitivity": mt["sens"],
        "specificity": mt["spec"],
        "PR_AUC": mt["prauc"],
        "predicted_positive_rate": mt["pos"]
    },
    {
        "model": "Fused linear probe",
        "AUC": lp["auc"],
        "balanced_accuracy": lp["bacc"],
        "sensitivity": lp["sens"],
        "specificity": lp["spec"],
        "PR_AUC": lp["prauc"],
        "predicted_positive_rate": lp["pos"]
    }
])

T_TEST.to_csv(
    TEST_CSV,
    index=False
)

print("\nSaved:", TEST_CSV)


# =============================================================================
# INTERPRETATION
# =============================================================================

print(
    "\nReading guide:"
)

print(
    "If tuned RSAE approaches the linear probe, the tested RSAE "
    "hyperparameters may explain some of the earlier underperformance."
)

print(
    "If it remains clearly below the linear probe, the RSAE "
    "does not show an advantage over a linear probe on these features."
)

print(
    "The outer test result is based on one fold and should be treated "
    "as directional, not as a definitive performance estimate."
)
