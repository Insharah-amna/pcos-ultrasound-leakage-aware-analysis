
# =============================================================================
# E11 STANDALONE: RSAE learning-rate and batch-size sensitivity across seeds
#
# Purpose:
#   Test whether the RSAE classifier collapses at the paper's learning rate
#   and whether its behaviour changes across learning rates, batch sizes,
#   and grouped train/test splits.
#
# Experimental grid:
#   Learning rates: 0.01, 0.001, 0.0001
#   Batch sizes:    5, 32
#   Seeds:          42, 43, 44
#   Dropout:        0.5 (paper setting)
#   Epochs:         30
#
# Evaluation:
#   - One StratifiedGroupKFold test fold per seed.
#   - Frozen EfficientNetV2B3 features.
#   - Training-only feature standardisation.
#   - AUC and predicted-positive rate for each run.
#   - Collapse flag: AUC < 0.55 or predictions contain only one class.
#
# Inputs (created by the main analysis cell):
#   /kaggle/working/upg/pcosgen_index.csv
#   /kaggle/working/upg/feat_pcosgen_effnetv2b3.npy
#
# Output:
#   /kaggle/working/upg/T_E11_rsae.csv
#   Individual run predictions and final losses are saved as NPZ files.
#
# Resumable:
#   Completed runs are skipped when the script is rerun.
#
# Note:
#   This evaluates one grouped test fold per seed, not full five-fold
#   cross-validation for every hyperparameter combination.
# =============================================================================

import time
import numpy as np
import pandas as pd
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, regularizers

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


# =============================================================================
# CONFIGURATION
# =============================================================================

OUT = Path("/kaggle/working/upg")

GROUP_COL = "g60"

LRS = (1e-2, 1e-3, 1e-4)
BATCHES = (5, 32)
SEEDS = (42, 43, 44)

EPOCHS = 30
DROP = 0.5


# =============================================================================
# LOAD INPUTS AND VERIFY ALIGNMENT
# =============================================================================

for need in ("pcosgen_index.csv", "feat_pcosgen_effnetv2b3.npy"):
    assert (OUT / need).exists(), (
        f"{OUT / need} missing - run the main analysis cell first."
    )

PG = pd.read_csv(OUT / "pcosgen_index.csv")

y = PG["y"].values.astype(int)
G = PG[GROUP_COL].values

X = np.load(OUT / "feat_pcosgen_effnetv2b3.npy")

assert len(PG) == len(X), (
    f"Index/feature mismatch: {len(PG)} rows vs "
    f"{len(X)} feature vectors."
)

assert len(y) == len(G) == len(X), (
    "Labels, groups and feature vectors must have the same length."
)

assert set(np.unique(y)).issubset({0, 1}), (
    "Expected binary labels encoded as 0 and 1."
)

print(f"Loaded {len(y)} images.")
print(f"Feature shape: {X.shape}")
print(f"Group column: {GROUP_COL}")
print(f"Number of groups: {len(np.unique(G))}")

# IMPORTANT:
# The feature cache must have been generated using the same row order
# as pcosgen_index.csv. Matching row counts alone cannot verify ordering.


# =============================================================================
# RSAE CLASSIFIER
# =============================================================================

def rsae(Xtr, ytr, lr, bs, seed):

    tf.keras.utils.set_random_seed(seed)

    inp = layers.Input((Xtr.shape[1],))
    x = inp

    for h in (1024, 512, 256):
        x = layers.Dense(
            h,
            activation="relu",
            kernel_regularizer=regularizers.l1(1e-6)
        )(x)

        x = layers.Dropout(DROP)(x)

    m = tf.keras.Model(
        inp,
        layers.Dense(1, activation="sigmoid")(x)
    )

    m.compile(
        tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy"
    )

    cw = {
        0: 0.5 / (1 - ytr.mean()),
        1: 0.5 / ytr.mean()
    }

    hist = m.fit(
        Xtr,
        ytr,
        epochs=EPOCHS,
        batch_size=bs,
        verbose=0,
        class_weight=cw
    )

    return m, hist.history["loss"][-1]


# =============================================================================
# RUN EXPERIMENTAL GRID
# =============================================================================

rows = []
t0 = time.time()

for sd in SEEDS:

    # One grouped train/test split for each seed
    tr, te = next(
        StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=sd
        ).split(X, y, G)
    )

    # Verify that no group occurs in both partitions
    assert not (
        set(G[tr]) & set(G[te])
    ), f"Group leakage detected for seed {sd}."

    # Fit scaler on training data only
    sc = StandardScaler().fit(X[tr])

    Xtr = sc.transform(X[tr])
    Xte = sc.transform(X[te])

    for lr in LRS:
        for bs in BATCHES:

            f = OUT / f"rsae_grid_{sd}_{lr}_{bs}.npz"

            if f.exists():

                # Reuse completed run
                with np.load(f) as z:
                    p = z["p"]
                    loss = float(z["loss"])

            else:

                # Train RSAE
                m, loss = rsae(
                    Xtr,
                    y[tr],
                    lr,
                    bs,
                    sd
                )

                p = m.predict(
                    Xte,
                    verbose=0
                ).ravel()

                # Save predictions and final training loss
                np.savez(
                    f,
                    p=p,
                    loss=loss
                )

                tf.keras.backend.clear_session()

            # Evaluate predictions
            auc = roc_auc_score(y[te], p)
            pos = float(np.mean(p >= 0.5))

            collapsed = bool(
                auc < 0.55 or pos in (0.0, 1.0)
            )

            rows.append(
                dict(
                    seed=sd,
                    lr=lr,
                    batch=bs,
                    AUC=auc,
                    pred_pos_rate=pos,
                    final_loss=loss,
                    collapsed=collapsed
                )
            )

            print(
                f"seed {sd} "
                f"lr {lr:<7} "
                f"batch {bs:<2} | "
                f"AUC {auc:.3f} | "
                f"predicted-positive rate {pos:.2f} | "
                f"final loss {loss:.3f} | "
                f"{time.time() - t0:.0f}s",
                flush=True
            )


# =============================================================================
# SAVE RESULTS
# =============================================================================

T = pd.DataFrame(rows)

T.to_csv(
    OUT / "T_E11_rsae.csv",
    index=False
)

print("\nSummary over seeds (one grouped fold per seed):")

print(
    T.groupby(["lr", "batch"]).agg(
        AUC_mean=("AUC", "mean"),
        AUC_min=("AUC", "min"),
        AUC_max=("AUC", "max"),
        pos_rate_mean=("pred_pos_rate", "mean"),
        collapsed_runs=("collapsed", "sum"),
        runs=("AUC", "size")
    ).round(3).to_string()
)

print(
    "\n'collapsed' = AUC < 0.55 or the network predicts "
    "one class for every test image."
)

print("\nSaved:", OUT / "T_E11_rsae.csv")
