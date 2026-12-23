# Leakage-aware and shortcut-aware analysis of PCOS ultrasound classifiers

Code accompanying the manuscript on duplicate-aware validation, descriptor ("shortcut") floors and independent clinical
testing for ultrasound-based classification of polycystic ovarian morphology. As a case study it reproduces and
re-evaluates MMFEDL-DPCOS (Kranthi et al., Scientific Reports 16, 9977, 2026).

> Status: code accompanying a manuscript in preparation. A permanent archive (Zenodo DOI) will be added here when available.

## What is in this repository
- `code/` : the analysis scripts. Each is a self-contained notebook cell written for **Kaggle notebooks with a GPU and Internet on**.
- `requirements.txt`, `LICENSE` (MIT, code only).

## What is NOT in this repository
- **No images.** Obtain the datasets from their original sources (check each licence):
  - PCOSGen (training part: https://zenodo.org/records/14592001, test part: https://zenodo.org/records/14591782)
  - Figshare PCOS dataset (https://doi.org/10.6084/m9.figshare.27682557.v1)
  - Borna et al. ovarian ultrasound dataset, CC BY 4.0 (https://github.com/HananSaadat/ovarian_ultrasound_dataset; Frontiers in Physiology 16:1520898, 2025)
- Cached features and intermediate files (they are large and are recreated by the scripts).

## Setup notes
- Scripts read from `/kaggle/input` and write to `/kaggle/working`; some contain a placeholder such as `YOUR-FIGSHARE-DATASET` or
  `YOUR-PCOSGEN-DATASET` that you must replace with the path of the dataset attached to your notebook.
- Stages cache their results, so most scripts can be re-run to resume.
- Seeds 42, 43 and 44 are used throughout. Runtimes are given in each script's header.

## Where each result in the manuscript comes from
| Manuscript section | Script(s) in `code/` |
| --- | --- |
| 7.1 Reproduction on Figshare | `mmfedl_dpcos_reproduction.py` |
| 7.2 Why Figshare cannot validate the claims | `shortcut_leakage_diagnostics.py` |
| 7.3 PCOSGen audit, duplicate clusters, threshold check | `dataset_integration_audit.py`, `audit_calibration.py`, `cluster_groups_protocol.py` |
| 7.4 Descriptor floors, border/centre control, framing clean-up | `deep_features_shortcut_control.py`, `shortcut_suppression_preprocessing.py` |
| 7.5 Paper's pipeline, RSAE diagnostics and grid, fusion ablation | `pcosgen_mmfedl_group_aware_evaluation.py`, `followup_fusion_rsae_diagnostic.py`, `e11_rsae_grid_standalone.py` |
| 7.6 Frozen EfficientNetV2B3 pipeline with nested tuning | `final_pipeline_evaluation.py` |
| 7.7 Cross-dataset findings (Figshare and PCOSGen) | `cross_dataset_diagnostic.py`, `cross_dataset_overlap_removed.py` |
| 7.8 Pre-specified robust-training experiment | `robust_training_experiment.py` |
| 7.9 to 7.14 foundation backbones, paired gains, erasure, adjusted AUC, clinical test, calibration, pseudo-sites, 80-bit clusters | the main experiment pipeline (see below) |
| 7.15 Same-learner test | `gb_deep_plus_descriptors_test.py` |
| 7.10b, 7.11b, 7.12b, 7.13 (failure cases), 7.16 | `additional_validation_analyses.py` |
| Clinical images: unpacking the archive, nearest-pair figure | `extract_external_dataset.py`, `external_overlap_check.py` |
| Release files (cluster ids, folds, MD5 list) | `build_zenodo_package.py` |

## Suggested run order (Kaggle)
1. `extract_external_dataset.py` (unpack the clinical archive), then the main experiment pipeline (features, clusters, floors, paired tests, erasure, clinical test).
2. `gb_deep_plus_descriptors_test.py`, `additional_validation_analyses.py`, `e11_rsae_grid_standalone.py` (all reuse the cached files).
3. The earlier exploratory scripts can be run independently of these (see the table above).

## Data files
`data/pcosgen_clusters_and_folds.csv` (cluster ids at 40, 60 and 80 bits, fold ids per seed, MD5 of each PCOSGen file) is produced by `build_zenodo_package.py`.

## Citation
[The manuscript citation and the Zenodo DOI will be added here when available.]
