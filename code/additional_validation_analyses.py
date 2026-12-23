# =============================================================================
# REVIEWER-RESPONSE CHECKS (one standalone cell; reads the files cached in /kaggle/working/upg)
#  P1 LADDER   strict content-free floor (fan geometry + metadata only), then + brightness, then + thumbnail;
#              same-learner (boosted) test: do 64 deep components add to EACH rung?
#  P2 ERASURE  random-subspace control: erase 260 dimensions tied to row-SHUFFLED descriptors (20 repeats) and
#              compare the AUC with the real erasure of geometry + metadata (EfficientNetV2B3, DINOv2)
#  P3 AAUC     covariate-adjusted AUC with 5, 10 and 20 strata (control = the floor itself)
#  P4 CLINICAL contrasts PCO vs rest / PCO vs dominant follicle / PCO vs normal, incl. a strict content-free floor,
#              plus a DINOv2 nearest-neighbour overlap check between the clinical set and PCOSGen
#  P5 FAILURES gallery of the most confident false positives / false negatives + their geometry pseudo-site
# Needs in /kaggle/working/upg: pcosgen_index.csv, base_pcosgen.npz, feat_pcosgen_*.npy, base_external.npz,
#   feat_external_*.npy, ext_data/ (unpacked clinical images). Resumable. Expected time about 45-75 minutes.
# =============================================================================
import os, re, time, warnings
import numpy as np, pandas as pd, cv2
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from IPython.display import Image as IPImage, display
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

OUT = Path("/kaggle/working/upg"); SEEDS, K, NPC, NB = [42, 43, 44], 5, 64, 2000
RUN = dict(ladder=True, erasure=True, aauc=True, clinical=True, failures=True)
LADDER_CUTS, MAIN_CUT = ["g60"], "g60"            # add "g80" to LADDER_CUTS for the stricter grouping (about twice the time)
NAMES = {"EfficientNetV2B3": "effnetv2b3", "DINOv2": "dinov2_vitb14", "BiomedCLIP": "biomedclip"}

PG = pd.read_csv(OUT / "pcosgen_index.csv"); y = PG["y"].values.astype(int); N = len(y)
B = np.load(OUT / "base_pcosgen.npz"); META, THUMB, GEOM, BRIGHT = B["META"], B["THUMB"], B["GEOM"], B["BRIGHT"]
DEEP = {k: np.load(OUT / f"feat_pcosgen_{v}.npy") for k, v in NAMES.items()}
RUNGS = {"geometry + metadata": np.hstack([GEOM, META]),
         "+ brightness": np.hstack([GEOM, META, BRIGHT]),
         "+ thumbnail (= all four)": np.hstack([META, THUMB, GEOM, BRIGHT])}

def hgb(): return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced", random_state=0)
def lrp(C=0.01): return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=4000))
def folds(cut, sd): return StratifiedGroupKFold(K, shuffle=True, random_state=sd).split(np.zeros(N), y, PG[cut].values)
def cboot(fn, G, n=NB, seed=0):
    r = np.random.default_rng(seed); ug = np.unique(G); mem = {g: np.where(G == g)[0] for g in ug}; v = []
    for _ in range(n):
        i = np.concatenate([mem[g] for g in r.choice(ug, len(ug), replace=True)])
        if len(set(y[i])) > 1: v.append(fn(i))
    return np.percentile(v, [2.5, 97.5])
def pcs(k, tr, te):
    sc = StandardScaler().fit(DEEP[k][tr]); p = PCA(NPC, random_state=0).fit(sc.transform(DEEP[k][tr]))
    return p.transform(sc.transform(DEEP[k][tr])), p.transform(sc.transform(DEEP[k][te]))
def oof(tag, cut, build, model):
    f = OUT / f"chk_{tag}_{cut}.npy"
    if f.exists(): return np.load(f)
    P = np.zeros((len(SEEDS), N), np.float32); t0 = time.time()
    for si, sd in enumerate(SEEDS):
        for tr, te in folds(cut, sd):
            Xtr, Xte = build(tr, te); P[si, te] = model().fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    np.save(f, P); print(f"   {tag} [{cut}] {time.time()-t0:.0f}s", flush=True); return P
def auc(P): return np.mean([roc_auc_score(y, P[i]) for i in range(len(P))])

# ------------------------------------------------------------------ P1 LADDER
if RUN["ladder"]:
    print("\n[P1] Low-level descriptor floors and the same-learner deep-feature comparison")
    rows = []
    for cut in LADDER_CUTS:
        G = PG[cut].values
        for rn, R in RUNGS.items():
            f_old = OUT / f"gbtest_{cut}_descriptors.npy"
            PA = np.load(f_old) if (rn.startswith("+ thumbnail") and f_old.exists()) else oof("rung_" + re.sub(r"\W+", "", rn), cut, lambda tr, te, R=R: (R[tr], R[te]), hgb)
            pa = PA.mean(0); aA = auc(PA)
            for k in DEEP:
                f_b = OUT / f"gbtest_{cut}_both_{k}.npy"
                PB = np.load(f_b) if (rn.startswith("+ thumbnail") and f_b.exists()) else oof("both_" + re.sub(r"\W+", "", rn) + "_" + k, cut,
                        lambda tr, te, R=R, k=k: (np.hstack([R[tr], pcs(k, tr, te)[0]]), np.hstack([R[te], pcs(k, tr, te)[1]])), hgb)
                pb = PB.mean(0); d = roc_auc_score(y, pb) - roc_auc_score(y, pa)
                lo, hi = cboot(lambda i: roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]), G)
                rows.append(dict(cut=cut, floor=rn, AUC_floor=aA, backbone=k, AUC_floor_plus_deep=auc(PB), gain=d, ci_low=lo, ci_high=hi))
                print(f"   {cut} | floor: {rn:26s} AUC {aA:.4f} | + {k:16s} {auc(PB):.4f} | gain {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "T_chk_ladder.csv", index=False)
    print("   Reading: if the STRICT floor (geometry + metadata) is clearly below the deep models, the headline 'explained by non-medical cues'")
    print("   must be limited to the bigger floors, which include thumbnail and brightness (these may carry real follicle signal).")

# ------------------------------------------------------------------ P2 ERASURE CONTROL
class LEACE:                                                       # closed form, as in the main analysis
    def fit(self, X, Z, eps=1e-6):
        self.mu = X.mean(0); Xc = X - self.mu; Zc = Z - Z.mean(0); n = len(X)
        Sxx = Xc.T @ Xc / n; Sxz = Xc.T @ Zc / n
        w, V = np.linalg.eigh(Sxx); w = np.clip(w, 0, None); keep = w > eps * w.max()
        W = (V[:, keep] / np.sqrt(w[keep])) @ V[:, keep].T; Wi = (V[:, keep] * np.sqrt(w[keep])) @ V[:, keep].T
        U, s, _ = np.linalg.svd(W @ Sxz, full_matrices=False); U = U[:, s > eps * max(s.max(), eps)]
        self.rank = U.shape[1]; self.P = Wi @ (U @ U.T) @ W; return self
    def transform(self, X): return X - (X - self.mu) @ self.P.T
if RUN["erasure"]:
    print("\n[P2] Random-subspace control for erasure (clusters:", MAIN_CUT + ", seed 42 folds, fixed C = 0.01, 20 repeats)")
    Zreal = np.hstack([GEOM, META]).astype(np.float64); NREP = 20; res = []
    def erase_auc(X, Z):
        P = np.zeros(N); rk = []
        for tr, te in folds(MAIN_CUT, 42):
            if Z is None: Xtr, Xte = X[tr], X[te]
            else: er = LEACE().fit(X[tr], Z[tr]); rk.append(er.rank); Xtr, Xte = er.transform(X[tr]), er.transform(X[te])
            P[te] = lrp().fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        return roc_auc_score(y, P), (int(np.mean(rk)) if rk else 0)
    for k in ["EfficientNetV2B3", "DINOv2"]:
        X = DEEP[k].astype(np.float64); base, _ = erase_auc(X, None); real, rk = erase_auc(X, Zreal)
        null = []
        for r in range(NREP):
            Zp = Zreal[np.random.default_rng(r).permutation(N)]; null.append(erase_auc(X, Zp)[0])
        null = np.array(null); pval = (np.sum(null <= real) + 1) / (NREP + 1)
        print(f"   {k:16s} no erasure {base:.3f} | real erasure (rank about {rk}) {real:.3f} | shuffled-descriptor erasure: mean {null.mean():.3f}, sd {null.std():.3f}, min {null.min():.3f}, max {null.max():.3f} | empirical p = {pval:.3f}", flush=True)
        res.append(dict(backbone=k, no_erasure=base, real=real, rank=rk, null_mean=null.mean(), null_sd=null.std(), null_min=null.min(), null_max=null.max(), p=pval))
    pd.DataFrame(res).to_csv(OUT / "T_chk_erasure_control.csv", index=False)
    print("   Reading: if the real erasure is far below the whole shuffled distribution, the drop is not just 'many dimensions removed'.")

# ------------------------------------------------------------------ P3 AAUC with more strata
LRP = {}
if RUN["aauc"] or RUN["failures"]:
    print("\n[P3] Deep linear-probe OOF predictions (fixed C = 0.01) and covariate-adjusted AUC with 5, 10, 20 strata")
    for k in DEEP: LRP[k] = oof("lr_" + k, MAIN_CUT, lambda tr, te, k=k: (DEEP[k][tr], DEEP[k][te]), lrp)
    f_old = OUT / f"gbtest_{MAIN_CUT}_descriptors.npy"
    PF = np.load(f_old) if f_old.exists() else oof("floor_all", MAIN_CUT, lambda tr, te: (RUNGS["+ thumbnail (= all four)"][tr], RUNGS["+ thumbnail (= all four)"][te]), hgb)
    pf = PF.mean(0)
if RUN["aauc"]:
    G = PG[MAIN_CUT].values; rows = []
    def aauc(p, idx, strata):
        num = den = 0.0
        for s in np.unique(strata):
            m = idx[strata[idx] == s]
            if len(set(y[m])) < 2: continue
            w = y[m].sum(); num += w * roc_auc_score(y[m], p[m]); den += w
        return num / den if den else np.nan
    allidx = np.arange(N)
    for ns in (5, 10, 20):
        strata = pd.qcut(pd.Series(pf).rank(method="first"), ns, labels=False).values
        ctrl = aauc(pf, allidx, strata); line = f"   {ns:2d} strata | control (floor itself) {ctrl:.3f}"
        for k in DEEP:
            p = LRP[k].mean(0); a = aauc(p, allidx, strata); lo, hi = cboot(lambda i: aauc(p, i, strata), G, n=1000)
            line += f" | {k} {a:.3f} [{lo:.3f},{hi:.3f}]"; rows.append(dict(strata=ns, backbone=k, AAUC=a, ci_low=lo, ci_high=hi, control=ctrl))
        print(line, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "T_chk_aauc.csv", index=False)
    print("   Reading: if the control does not approach 0.5 even with 20 strata, move AAUC to the supplement.")

# ------------------------------------------------------------------ P4 CLINICAL
def ext_label(p):
    s = "/".join(Path(p).parts[-3:]).lower()
    if "dominant" in s or re.search(r"\bdf\b", s): return "DF"
    if "pco" in s or "polycystic" in s: return "PCO"
    if "normal" in s: return "Normal"
    return None
if RUN["clinical"]:
    print("\n[P4] Clinical set: contrasts and a strict content-free floor")
    EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    ep = sorted(str(Path(r) / f) for r, _, fs in os.walk(OUT / "ext_data") for f in fs if Path(f).suffix.lower() in EXT)
    ep = [p for p in ep if ext_label(p)]; el = np.array([ext_label(p) for p in ep]); BE = np.load(OUT / "base_external.npz")
    assert len(ep) == len(BE["META"]) == 301, f"clinical images {len(ep)} vs cached {len(BE['META'])}"
    EF = {k: np.load(OUT / f"feat_external_{v}.npy") for k, v in NAMES.items()}
    scores = {}
    for k in DEEP: scores["deep: " + k] = lrp().fit(DEEP[k], y).predict_proba(EF[k])[:, 1]
    fl = {"floor: geometry + metadata (strict)": (RUNGS["geometry + metadata"], np.hstack([BE["GEOM"], BE["META"]])),
          "floor: geometry": (GEOM, BE["GEOM"]), "floor: brightness": (BRIGHT, BE["BRIGHT"]), "floor: thumbnail": (THUMB, BE["THUMB"])}
    for nm, (Xa, Xb) in fl.items(): scores[nm] = hgb().fit(Xa, y).predict_proba(Xb)[:, 1]
    contrasts = {"PCO vs rest": np.ones(len(el), bool), "PCO vs dominant follicle": el != "Normal", "PCO vs normal": el != "DF"}
    rng = np.random.default_rng(0); rows = []
    print(f"   {'model':40s} " + " | ".join(f"{c:>34s}" for c in contrasts))
    for nm, s in scores.items():
        cells = []
        for cn, m in contrasts.items():
            yy = (el[m] == "PCO").astype(int); ss = s[m]; a = roc_auc_score(yy, ss); b = []
            for _ in range(NB):
                i = rng.integers(0, len(yy), len(yy))
                if len(set(yy[i])) > 1: b.append(roc_auc_score(yy[i], ss[i]))
            lo, hi = np.percentile(b, [2.5, 97.5]); cells.append(f"{a:.3f} [{lo:.3f},{hi:.3f}] (n={m.sum()})"); rows.append(dict(model=nm, contrast=cn, AUC=a, ci_low=lo, ci_high=hi, n=int(m.sum())))
        print(f"   {nm:40s} " + " | ".join(f"{c:>34s}" for c in cells), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "T_chk_clinical_contrasts.csv", index=False)
    # nearest-neighbour overlap check on DINOv2 features (cosine similarity)
    D = DEEP["DINOv2"].astype(np.float32); D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9
    E = EF["DINOv2"].astype(np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    ext_max = (E @ D.T).max(1); S = D @ D.T; g80 = PG["g80"].values; S[g80[:, None] == g80[None, :]] = -1   # ignore same-cluster images
    in_max = S.max(1); del S
    q = [5, 25, 50, 75, 95, 99]
    print("\n   DINOv2 cosine similarity to the nearest PCOSGen image (quantiles " + str(q) + "):")
    print("     clinical images            :", np.round(np.percentile(ext_max, q), 3))
    print("     PCOSGen, other 80-bit clusters:", np.round(np.percentile(in_max, q), 3))
    thr = np.percentile(in_max, 95)
    print(f"     clinical images above the PCOSGen 95th percentile ({thr:.3f}): {int((ext_max > thr).sum())} of {len(ext_max)}; max clinical similarity {ext_max.max():.3f}")

# ------------------------------------------------------------------ P5 FAILURE CASES
if RUN["failures"]:
    print("\n[P5] Failure-case gallery (EfficientNetV2B3 linear probe, grouped CV, mean over seeds)")
    p = LRP["EfficientNetV2B3"].mean(0); site = KMeans(6, n_init=10, random_state=0).fit_predict(GEOM)
    fp = np.where(y == 0)[0][np.argsort(-p[y == 0])[:12]]; fn = np.where(y == 1)[0][np.argsort(p[y == 1])[:12]]
    fig, ax = plt.subplots(4, 6, figsize=(15, 10)); big = lambda q: cv2.resize(cv2.imread(str(q), cv2.IMREAD_GRAYSCALE), (160, 160))
    for n, (idx, tag) in enumerate([(fp, "FALSE POSITIVE"), (fn, "FALSE NEGATIVE")]):
        for j, i in enumerate(idx):
            a = ax[n * 2 + j // 6, j % 6]; a.imshow(big(PG.path[i]), cmap="gray"); a.axis("off")
            a.set_title(f"{tag}\nscore {p[i]:.2f} | site {site[i]}", fontsize=8)
    plt.tight_layout(); f = OUT / "F_failure_cases.png"; plt.savefig(f, dpi=100); plt.close(); display(IPImage(filename=str(f)))
    err = np.concatenate([fp, fn])
    print("   pseudo-site of the 24 most confident errors:", dict(pd.Series(site[err]).value_counts().sort_index()), "| all images:", dict(pd.Series(site).value_counts().sort_index()))
    print("   Look at the pictures: are the errors images with unusual framing, text overlays, or labels that look wrong? Write 3-4 sentences.")
print("\nDONE. Tables T_chk_*.csv and F_failure_cases.png are in", OUT)
