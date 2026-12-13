"""Evaluation of Experiment 1 (all 70): test metrics (eeg_clean & resp_clean primary, all windows secondary), per-participant mean cosine (mean +/- SEM over the 11 test participants),
paired LoRA vs best classical baseline (classical = K, A1, A2, A3, A3c; best chosen on VALIDATION mean cosine), block-level circular-shift null (1,000 shifts; within each test block the
predicted patch-phase series is rotated against the true breathing phase by a random shift of 40 patches (20 s) to L-40 patches; equivalent to shifting the breathing phase relative to the EEG),
exploratory Spearman correlation of per-participant decoding with the participant's own ACC-midline (FCz, FC1, FC2, Cz) beta/gamma sinusoidal coupling z_i (from fz_rois_128hz_01s_all74_acc_midline.json).
Run from ~/fm-finetune/ubm after train_exp1_all70.py.  Writes results/exp1_all70_results.json."""
import json, time, numpy as np
from scipy import stats
NPERM = 1000; SEED = 20261215; T = 16
Z = np.load("results/exp1_all70_preds.npz"); TR = json.load(open("results/exp1_all70_train.json")); sp = json.load(open("splits/all70_stratified_split.json"))
MODELS = [k for k in ["K_constant", "A1_time_ridge", "A2_time_ridge_ctx5", "A3_spectral_ridge", "A3c_spectral_ridge_ctx5", "B_frozen_ubm_ridge", "C_lora_ubm"] if k in Z.files]
CLASSICAL = ["K_constant", "A1_time_ridge", "A2_time_ridge_ctx5", "A3_spectral_ridge", "A3c_spectral_ridge_ctx5"]
SC = Z["sc"]; ANG = np.arctan2(SC[..., 0], SC[..., 1]); split = Z["split"]; sub = Z["sub"]; task = Z["task"]; clean = Z["clean"]; start = Z["start"]
te = np.where(split == "test")[0]; blk = np.array([f"{s}_{t}" for s, t in zip(sub, task)]); te = te[np.lexsort((start[te], blk[te]))]
blocks = list(dict.fromkeys(blk[te])); segs = [te[blk[te] == b] for b in blocks]
for sg in segs: assert np.all(np.diff(start[sg]) == 8.0), "test block windows not contiguous"
TEST = sp["test"]; assert set(sub[te]) == set(TEST)
def cosmat(P, shifts=None):
    """per-patch cos(pred - true) for all test windows (in te order), with predicted series rolled within each block by shifts"""
    pa = np.arctan2(P[..., 0], P[..., 1]); out = np.zeros((len(te), T), np.float32); o = 0
    for k, sg in enumerate(segs):
        p = pa[sg].reshape(-1)
        if shifts is not None: p = np.roll(p, shifts[k])
        out[o:o + len(sg)] = np.cos(p.reshape(len(sg), T) - ANG[sg]); o += len(sg)
    return out
cl_te = clean[te]; sub_te = sub[te]
def summarise(cm):
    r = dict(pooled_clean=float(cm[cl_te].mean()), pooled_all=float(cm.mean()))
    pc = np.array([cm[cl_te & (sub_te == s)].mean() for s in TEST]); pa = np.array([cm[sub_te == s].mean() for s in TEST])
    r.update(ppt_mean_clean=float(pc.mean()), ppt_mean_all=float(pa.mean())); return r, pc, pa
rng = np.random.RandomState(SEED); SHIFTS = [[rng.randint(40, len(sg) * T - 40) for sg in segs] for _ in range(NPERM)]   # same shifts for every model
R = {}; PPT = {}
for m in MODELS:
    P = Z[m]; assert np.isfinite(P[te]).all(), m
    obs, pc, pa = summarise(cosmat(P)); PPT[m] = dict(clean=pc, all=pa)
    pa_ = np.arctan2(P[te][..., 0], P[te][..., 1]); err = np.degrees(np.abs(np.angle(np.exp(1j * (pa_ - ANG[te])))))
    null = {k: [] for k in obs}; nullp = []
    for sh in SHIFTS:
        o, npc, _ = summarise(cosmat(P, sh)); nullp.append(npc)
        for k, v in o.items(): null[k].append(v)
    nullp = np.array(nullp)
    out = dict(test_clean=dict(mean_cos=obs["pooled_clean"], mean_abs_err_deg=float(err[cl_te].mean()), frac_within_45=float((err[cl_te] <= 45).mean()), n_windows=int(cl_te.sum())),
               test_all=dict(mean_cos=obs["pooled_all"], mean_abs_err_deg=float(err.mean()), frac_within_45=float((err <= 45).mean()), n_windows=int(len(te))),
               per_participant_clean=dict(mean=float(pc.mean()), sem=float(pc.std(ddof=1) / np.sqrt(len(pc))), values=dict(zip(TEST, pc.round(5).tolist()))),
               per_participant_all=dict(mean=float(pa.mean()), sem=float(pa.std(ddof=1) / np.sqrt(len(pa))), values=dict(zip(TEST, pa.round(5).tolist()))),
               null={k: dict(obs=obs[k], null_mean=float(np.mean(v)), null_sd=float(np.std(v)), null_2p5=float(np.percentile(v, 2.5)), null_97p5=float(np.percentile(v, 97.5)),
                             excess_over_null=float(obs[k] - np.mean(v)), p_one_sided=float((1 + np.sum(np.array(v) >= obs[k])) / (NPERM + 1))) for k, v in null.items()},
               null_per_participant_clean={s: dict(obs=float(pc[i]), null_mean=float(nullp[:, i].mean()), p_one_sided=float((1 + np.sum(nullp[:, i] >= pc[i])) / (NPERM + 1))) for i, s in enumerate(TEST)},
               val_mean_cos=TR["model_info"].get(m, {}).get("val_mean_cos", TR["lora"].get("best_val_mean_cos") if m == "C_lora_ubm" else None))
    R[m] = out; print(m, {k: round(v["mean_cos"], 4) for k, v in out.items() if k.startswith("test")}, "ppt", round(out["per_participant_clean"]["mean"], 4), "+/-", round(out["per_participant_clean"]["sem"], 4),
                     "p(clean pooled)", out["null"]["pooled_clean"]["p_one_sided"], "excess", round(out["null"]["pooled_clean"]["excess_over_null"], 4), flush=True)
best_cl = max(CLASSICAL, key=lambda k: R[k]["val_mean_cos"])
def paired(a, b):
    d = PPT[a]["clean"] - PPT[b]["clean"]; t = stats.ttest_rel(PPT[a]["clean"], PPT[b]["clean"]); w = stats.wilcoxon(d)
    return dict(mean_diff=float(d.mean()), sem_diff=float(d.std(ddof=1) / np.sqrt(len(d))), n_positive=int((d > 0).sum()), n=len(d), t=float(t.statistic), p_t=float(t.pvalue), p_wilcoxon=float(w.pvalue))
PAIRED = {}
if "C_lora_ubm" in R: PAIRED[f"C_lora_ubm_vs_{best_cl}"] = paired("C_lora_ubm", best_cl)
for m in MODELS:
    if m != "K_constant": PAIRED[f"{m}_vs_K_constant"] = paired(m, "K_constant")
roi = json.load(open("results/fz_rois_128hz_01s_all74_acc_midline.json"))["results"]["paper_128Hz_0.1s_10bins_log"]["all_blocks"]; CORR = {}
for band in ("beta", "gamma"):
    zi = np.array([roi[band]["sinusoid"]["z_A_per_participant"][s] for s in TEST])
    for m in [x for x in ("C_lora_ubm", best_cl, "A3c_spectral_ridge_ctx5", "B_frozen_ubm_ridge") if x in R]:
        rho, p = stats.spearmanr(zi, PPT[m]["clean"]); CORR[f"{m}|acc_midline_{band}_z"] = dict(spearman_rho=float(rho), p=float(p), n=len(zi), z_values=dict(zip(TEST, zi.round(3).tolist())))
res = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), description=__doc__, split=dict(train=sp["train"], val=sp["val"], test=sp["test"], file="splits/all70_stratified_split.json", group=sp["group"]),
           window_counts=TR["meta"]["window_counts"], n_perm=NPERM, perm_seed=SEED, models=MODELS, best_classical_by_validation=best_cl, results=R, paired_tests=PAIRED, exploratory_coupling_correlation=CORR,
           training=dict(model_info=TR["model_info"], lora=TR["lora"], meta=TR["meta"]),
           notes=["The constant predictor K scores a positive mean cosine because the breathing-phase distribution is not uniform (the belt spends more time in some phases); excess_over_null is the relevant quantity.",
                  "Per-participant p values use 1,000 shifts and are uncorrected; the coupling correlation is exploratory with n = 11."])
json.dump(res, open("results/exp1_all70_results.json", "w"), indent=1); print("best classical (val):", best_cl); print(json.dumps(PAIRED, indent=0)); print(json.dumps({k: (round(v["spearman_rho"], 3), round(v["p"], 3)) for k, v in CORR.items()}))
