# =============================================================================
# BUILD THE ZENODO RESEARCH PACKAGE
#
# Creates a ZIP archive containing:
#   - PCOSGen image identifiers, labels, MD5 hashes, duplicate-cluster IDs
#     and grouped fold assignments.
#   - Figshare image file inventory with relative paths, MD5 hashes and sizes.
#   - Experimental result tables, figures and summary files.
#   - README documentation.
#
# Dataset images are intentionally excluded because their redistribution
# permissions and licences differ.
#
# Requires the previously generated files in /kaggle/working/upg.
# Update FIGSHARE_DIR before running.
# =============================================================================
import os, json, shutil, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

UPG = Path("/kaggle/working/upg"); PKG = Path("/kaggle/working/zenodo_package")
FIGSHARE_DIR = "/kaggle/input/datasets/momochan1/pcos-figshare-dataset/PCOS_figshare"
SEEDS, K = [42, 43, 44], 5
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
shutil.rmtree(PKG, ignore_errors=True); (PKG / "results").mkdir(parents=True)

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

# ---- 1. PCOSGen clusters + folds
assert (UPG / "pcosgen_index.csv").exists(), "pcosgen_index.csv not found in /kaggle/working/upg"
pg = pd.read_csv(UPG / "pcosgen_index.csv"); y = pg["y"].values.astype(int); g60 = pg["g60"].values
out = pd.DataFrame({"file": pg["path"].map(lambda p: Path(p).name), "label": y, "official_split": pg["split"],
                    "md5": [md5(p) for p in pg["path"]], "cluster_40": pg["g40"], "cluster_60": pg["g60"], "cluster_80": pg["g80"]})
for sd in SEEDS:                                               # same call as the experiments: folds depend only on y, groups and the seed
    fold = np.zeros(len(y), int)
    for k, (tr, te) in enumerate(StratifiedGroupKFold(K, shuffle=True, random_state=sd).split(np.zeros(len(y)), y, g60)): fold[te] = k
    out[f"fold_seed{sd}"] = fold
out.to_csv(PKG / "pcosgen_clusters_and_folds.csv", index=False); print("pcosgen_clusters_and_folds.csv:", out.shape)

# ---- 2. Figshare file list with MD5
rows = []
for r, _, fs in os.walk(FIGSHARE_DIR):
    for f in sorted(fs):
        if Path(f).suffix.lower() in EXT:
            p = os.path.join(r, f); rows.append(dict(relative_path=os.path.relpath(p, FIGSHARE_DIR), folder=Path(r).name, md5=md5(p), bytes=os.path.getsize(p)))
fs_df = pd.DataFrame(rows); fs_df.to_csv(PKG / "figshare_file_list_md5.csv", index=False)
print("figshare_file_list_md5.csv:", fs_df.shape, "| per folder:", fs_df.folder.value_counts().to_dict())

# ---- 3. results
n = 0
for pat in ("T_*.csv", "F_*.png", "summary.json"):
    for f in UPG.glob(pat): shutil.copy(f, PKG / "results" / f.name); n += 1
for f in Path("/kaggle/working").glob("*.json"): shutil.copy(f, PKG / "results" / f.name); n += 1
print("result files copied:", n)

# ---- 4. README
(PKG / "README.md").write_text("""# Shortcut-aware re-evaluation of PCOS ultrasound classifiers - data and code package

Companion to: "Reproducing a multimodal feature-fusion method for PCOS ultrasound classification: duplicate clusters,
shortcut floors and an independent clinical test".

## Contents
- pcosgen_clusters_and_folds.csv: for each PCOSGen image: label ('polycystic ovary visible' = 1), official split, MD5,
  duplicate-cluster ids from average-linkage clustering of a 256-bit orientation-invariant dHash at 40, 60 and 80 bits,
  and the grouped 5-fold assignment for seeds 42, 43, 44 (clusters at 60 bits).
- figshare_file_list_md5.csv: relative path, folder (class), MD5 and size of the copy of the Figshare PCOS dataset used.
- results/: tables (T_*.csv), figures (F_*.png) and summaries produced by the experiments.
- code/: the analysis scripts (see below).

## Not included
No images. Obtain them from the original sources: PCOSGen (Zenodo records 14592001 and 14591782), the Figshare PCOS dataset
(doi:10.6084/m9.figshare.27682557.v1) and the Borna et al. ovarian ultrasound dataset (Frontiers in Physiology 2025,
https://github.com/HananSaadat/ovarian_ultrasound_dataset, CC BY 4.0).

## Environment
Kaggle notebooks with GPU; Python, TensorFlow 2.21.0, PyTorch, open_clip, scikit-learn. Seeds 42, 43, 44.

## Licence
Tables and figures: CC BY 4.0. Code: MIT (add the licence file before publishing).
""")

(PKG / "code").mkdir(exist_ok=True)

print("\nPackage directory created:", PKG)
print("Copy your analysis scripts into:", PKG / "code")
print("Then run the following command to create the final ZIP:")

# Run after copying the scripts:
# shutil.make_archive("/kaggle/working/pcos_shortcut_study_package", "zip", PKG)
