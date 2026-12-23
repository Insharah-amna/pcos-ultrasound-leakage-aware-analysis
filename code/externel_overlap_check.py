
# =============================================================================
# EXTERNAL DATASET OVERLAP CHECK: BORNA vs PCOSGEN
#
# Purpose:
#   Examine the reported near-duplicate overlap between external Borna images
#   and PCOSGen images.
#
# Analysis:
#   1. Report the percentage of external images whose nearest PCOSGen image
#      falls within several Hamming-distance thresholds.
#   2. Display randomly selected external/PCOSGen nearest-neighbour pairs
#      across different distance ranges for visual inspection.
#
# Distance ranges:
#   0-20, 21-40, 41-60, 61-80, and 81-120 bits.
#
# Output:
#   F_external_overlap_pairs.png
#
# Requires:
#   Run in a new cell of the same live session after the main analysis cell.
#   Variables: EB, BASE, ep, el, PG, min_hamming, OUT, y.
#
# Note:
#   Hash similarity indicates visual similarity, not definitive confirmation
#   that two images originate from the same ultrasound scan.
# =============================================================================

import numpy as np
import cv2
import matplotlib.pyplot as plt

from pathlib import Path
from IPython.display import Image as IPImage, display


# =============================================================================
# CONFIGURATION AND OUTPUT DIRECTORY
# =============================================================================

OUT = Path(OUT)
OUT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# NEAREST-NEIGHBOUR HASH DISTANCES
# =============================================================================

D = min_hamming(EB["H"], BASE["H"])

dmin = D.min(axis=1)
nn = D.argmin(axis=1)

del D

print(
    "Share of external images (n = %d) whose nearest PCOSGen image "
    "is within T bits:" % len(dmin)
)

for t in (0, 10, 20, 30, 40, 60, 80, 100):
    print(
        f"   T<={t:<3}: {100 * np.mean(dmin <= t):5.1f}%"
    )

print(
    "Median nearest distance:",
    float(np.median(dmin))
)


# =============================================================================
# IMAGE LOADING
# =============================================================================

def load_gray_image(path):
    """Load and resize an image for side-by-side visual inspection."""

    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if im is None:
        raise ValueError(f"Could not read image: {path}")

    return cv2.resize(
        im,
        (128, 128),
        interpolation=cv2.INTER_AREA
    )


# =============================================================================
# SAMPLE NEAREST-NEIGHBOUR PAIRS
# =============================================================================

rng = np.random.default_rng(0)

bins = [
    (0, 20),
    (21, 40),
    (41, 60),
    (61, 80),
    (81, 120)
]

fig, ax = plt.subplots(
    len(bins),
    4,
    figsize=(12, 2.4 * len(bins))
)

for r, (lo, hi) in enumerate(bins):

    cand = np.where(
        (dmin >= lo) & (dmin <= hi)
    )[0]

    pick = (
        rng.choice(
            cand,
            min(4, len(cand)),
            replace=False
        )
        if len(cand)
        else []
    )

    for c in range(4):

        ax[r, c].axis("off")

        if c < len(pick):

            i = int(pick[c])
            j = int(nn[i])

            external_img = load_gray_image(ep[i])
            pcosgen_img = load_gray_image(PG.path[j])

            pair = np.hstack([
                external_img,
                pcosgen_img
            ])

            ax[r, c].imshow(pair, cmap="gray")

            ax[r, c].set_title(
                f"bits {lo}-{hi}\n"
                f"external {el[i]}\n"
                f"PCOSGen label {int(y[j])}",
                fontsize=8
            )


# =============================================================================
# SAVE AND DISPLAY FIGURE
# =============================================================================

plt.tight_layout()

f = OUT / "F_external_overlap_pairs.png"

plt.savefig(
    f,
    dpi=110,
    bbox_inches="tight"
)

plt.close()

display(IPImage(filename=str(f)))

print(
    "\nLeft = external (Borna) image; "
    "right = nearest PCOSGen image."
)

print(
    "Inspect the pairs to assess at which distance range "
    "visual similarity no longer suggests the same scan."
)
