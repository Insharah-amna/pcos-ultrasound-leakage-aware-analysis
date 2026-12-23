# =============================================================================
# FAIR TEST: Do deep features add information beyond low-level descriptors?
#
# Same learner (gradient boosting) on all three feature sets:
#   A: Low-level descriptors (metadata, thumbnail, fan geometry, brightness)
#   B: Descriptors + first 64 principal components of deep features
#      (PCA fitted on the training fold only)
#   C: The 64 principal components alone (reference)
#
# Grouped 5-fold CV x 3 seeds, with paired cluster-bootstrap CIs for
# AUC(B) - AUC(A).
#
# Evidence of additional predictive information: the B-A interval lies
# entirely above zero.
#
# Requires caches from the main analysis cell in /kaggle/working/upg.
# Each model's OOF predictions are saved for resuming completed runs.
# =============================================================================
import time, numpy as np, pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

OUT = Path("/kaggle/working/upg")
CUTS, SEEDS, K, NPC, N_BOOT = ["g60", "g80"], [42, 43, 44], 5, 64, 2000
BACKS = {"EfficientNetV2B3": "effnetv2b3", "DINOv2": "dinov2_vitb14", "BiomedCLIP": "biomedclip"}
for need in ["pcosgen_index.csv", "base_pcosgen.npz"] + [f"feat_pcosgen_{v}.npy" for v in BACKS.values()]:
    assert (OUT / need).exists(), f"{OUT/need} missing - run the big cell first."
PG = pd.read_csv(OUT / "pcosgen_index.csv"); y = PG["y"].values.astype(int); N = len(y)
B = np.load(OUT / "base_pcosgen.npz")
DESC = np.concatenate([B["META"], B["THUMB"], B["GEOM"], B["BRIGHT"]], 1)         # same order as the big cell's 'all floors'
DEEP = {k: np.load(OUT / f"feat_pcosgen_{v}.npy") for k, v in BACKS.items()}
assert DESC.shape[0] == N, "Descriptor rows do not match the index CSV."

for k, v in DEEP.items():
    assert v.ndim == 2, f"{k} features must be a 2D array."
    assert v.shape[0] == N, (
        f"{k} feature rows do not match the index CSV."
    )
    assert v.shape[1] >= NPC, (
        f"{k} has fewer than {NPC} feature dimensions."
    )

for key in ["META", "THUMB", "GEOM", "BRIGHT"]:
    assert B[key].shape[0] == N, (
        f"{key} rows do not match the index CSV."
    )

print("descriptor dimension:", DESC.shape[1], "| deep dimensions:", {k: v.shape[1] for k, v in DEEP.items()})

def hgb(): return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced", random_state=0)
def pcs(k, tr, te):
    sc = StandardScaler().fit(DEEP[k][tr]); p = PCA(NPC, random_state=0).fit(sc.transform(DEEP[k][tr]))
    return p.transform(sc.transform(DEEP[k][tr])), p.transform(sc.transform(DEEP[k][te]))
def build_desc(tr, te): return DESC[tr], DESC[te]
def build_deep(k):
    return lambda tr, te: pcs(k, tr, te)
def build_both(k):
    def f(tr, te):
        a, b = pcs(k, tr, te); return np.hstack([DESC[tr], a]), np.hstack([DESC[te], b])
    return f

def oof(cut, name, build):
    f = OUT / f"gbtest_{cut}_{name}.npy"
    if f.exists(): return np.load(f)
    G = PG[cut].values; P = np.zeros((len(SEEDS), N), np.float32); t0 = time.time()
    for si, sd in enumerate(SEEDS):
        for tr, te in StratifiedGroupKFold(K, shuffle=True, random_state=sd).split(np.zeros(N), y, G):
            Xtr, Xte = build(tr, te); P[si, te] = hgb().fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    np.save(f, P); print(f"   {cut} {name}: done in {time.time()-t0:.0f}s", flush=True); return P

def cboot(fn, G, n=N_BOOT, seed=0):
    r = np.random.default_rng(seed); ug = np.unique(G); mem = {g: np.where(G == g)[0] for g in ug}; v = []
    for _ in range(n):
        i = np.concatenate([mem[g] for g in r.choice(ug, len(ug), replace=True)])
        if len(set(y[i])) > 1: v.append(fn(i))
    assert len(v) > 0, "No valid bootstrap samples contained both classes."
    return np.percentile(v, [2.5, 97.5])

ALL = []
for cut in CUTS:
    G = PG[cut].values; print(f"\n=== clusters: {cut} ({len(np.unique(G))} clusters) ===")
    PA = oof(cut, "descriptors", build_desc); pa = PA.mean(0)
    aucA = [roc_auc_score(y, PA[i]) for i in range(len(SEEDS))]
    print(f"A  descriptors only, boosted        AUC {np.mean(aucA):.4f} (sd {np.std(aucA):.4f}) | PR-AUC {np.mean([average_precision_score(y, PA[i]) for i in range(len(SEEDS))]):.3f}")
    for k in DEEP:
        PB = oof(cut, f"both_{k}", build_both(k)); PC = oof(cut, f"deep_{k}", build_deep(k)); pb, pc = PB.mean(0), PC.mean(0)
        aucB = [roc_auc_score(y, PB[i]) for i in range(len(SEEDS))]; aucC = [roc_auc_score(y, PC[i]) for i in range(len(SEEDS))]
        d = roc_auc_score(y, pb) - roc_auc_score(y, pa)
        lo, hi = cboot(lambda i: roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]), G)
        d2 = roc_auc_score(y, pc) - roc_auc_score(y, pa)
        lo2, hi2 = cboot(lambda i: roc_auc_score(y[i], pc[i]) - roc_auc_score(y[i], pa[i]), G)
        print(f"B  descriptors + {k:16s} AUC {np.mean(aucB):.4f} (sd {np.std(aucB):.4f}) | B minus A = {d:+.4f} [{lo:+.4f}, {hi:+.4f}] -> "
              f"{'deep features ADD information' if lo > 0 else 'no clear gain' if hi >= 0 else 'WORSE than descriptors alone'}")
        print(f"C  {k:16s} PCA-64 alone, boosted AUC {np.mean(aucC):.4f} (sd {np.std(aucC):.4f}) | C minus A = {d2:+.4f} [{lo2:+.4f}, {hi2:+.4f}]")
        ALL.append(dict(cut=cut, backbone=k, AUC_A=np.mean(aucA), AUC_B=np.mean(aucB), AUC_C=np.mean(aucC), B_minus_A=d, B_ci_low=lo, B_ci_high=hi,
                        C_minus_A=d2, C_ci_low=lo2, C_ci_high=hi2))
T = pd.DataFrame(ALL); T.to_csv(OUT / "T_gb_deep_plus_descriptors.csv", index=False)
print("\nSaved", OUT / "T_gb_deep_plus_descriptors.csv")
print("Reading guide: B minus A > 0 with the interval above zero = deep features carry information the descriptors do not.")
print("An interval containing zero = no demonstrated gain; an interval below zero = the deep features add noise for the boosted learner.")
