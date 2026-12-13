"""Experiments 2/3 Stage 1, step 3: fast baselines on identical windows.  Run from ~/fm-finetune/ubm after exp23_extract.py.
Target y = 1 meditation (med1breath, med2), 0 thinking (think1, think2).  Primary set: eeg_clean & resp_clean windows (train/val/test); Experiment 2 sensitivity: all eeg_clean windows.
All scalers fit on train only; C (and fusion weight w, HGB settings, pooling choice) chosen on VALIDATION pooled window ROC-AUC.  Test participants never used for any choice.
Class weights 'balanced' in every classifier; balanced accuracy uses threshold 0 on the logit (probability 0.5).
Writes results/exp23_stage1_baselines.json and results/exp23_stage1_scores.npz."""
import json, time, numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
T0 = time.time(); log = lambda *s: print(f"[{(time.time()-T0):5.0f} s]", *s, flush=True)
F = np.load("results/exp23_features.npz"); E = np.load("results/exp23_frozen_ubm_emb.npz"); sp = json.load(open("splits/all70_stratified_split.json"))
for k in ("sub", "task", "start", "win"): assert (F[k] == E[k]).all()
y = F["y"].astype(int); split = F["split"]; sub = F["sub"]; task = F["task"]; block = F["block"]; both = F["both"]; BP = F["bp"]; BF = F["bf"]; BFN = list(F["bf_names"]); grp = F["group"]
Zp = E["emb"].astype(np.float32); Zmean = Zp.mean(1); Zms = np.concatenate([Zp.mean(1), Zp.std(1)], 1); del Zp
assert np.isfinite(BF[both]).all() and np.isfinite(BP).all() and np.isfinite(Zmean).all()
S = {k: np.where((split == k) & both)[0] for k in ("train", "val", "test")}; SE = {k: np.where(split == k)[0] for k in ("train", "val", "test")}
log("primary windows", {k: len(v) for k, v in S.items()}, "sensitivity (eeg_clean)", {k: len(v) for k, v in SE.items()})
CS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3, 10]
def lr_fit(X, ix, name):
    sc = StandardScaler().fit(X[ix["train"]]); Xs = sc.transform(X); best = None; curve = {}
    for C in CS:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Xs[ix["train"]], y[ix["train"]]); a = roc_auc_score(y[ix["val"]], m.decision_function(Xs[ix["val"]])); curve[str(C)] = a
        if best is None or a > best[0]: best = (a, C, m)
    assert np.isfinite(Xs).all(); log(name, "best C", best[1], "val AUC", round(best[0], 4)); return best[2].decision_function(Xs), dict(C=best[1], val_auc=best[0], val_auc_by_C=curve, n_features=int(X.shape[1])), best[2], sc
SC = {}; INFO = {}; MODEL = {}
# ---------------- primary set
SC["E0_majority"] = np.zeros(len(y)); INFO["E0_majority"] = dict(train_prior_meditation=float(y[S["train"]].mean()), note="constant score: AUC 0.5, balanced accuracy 0.5")
SC["E1_band_LR"], INFO["E1_band_LR"], _, _ = lr_fit(BP, S, "E1")
res = {}
for nm, Z_ in (("mean", Zmean), ("mean_sd", Zms)):
    res[nm] = lr_fit(Z_, S, "E2/" + nm)
pool = max(res, key=lambda k: res[k][1]["val_auc"]); SC["E2_frozen_UBM_LR"], INFO["E2_frozen_UBM_LR"], _, _ = res[pool]; INFO["E2_frozen_UBM_LR"]["pooling"] = pool; INFO["E2_frozen_UBM_LR"]["pooling_val_auc"] = {k: v[1]["val_auc"] for k, v in res.items()}
SC["E2_alt_pooling_other"] = res["mean_sd" if pool == "mean" else "mean"][0]; INFO["E2_alt_pooling_other"] = dict(pooling="mean_sd" if pool == "mean" else "mean", **res["mean_sd" if pool == "mean" else "mean"][1])
SC["R1_breath_LR"], INFO["R1_breath_LR"], r1m, r1sc = lr_fit(BF, S, "R1"); INFO["R1_breath_LR"]["feature_names"] = BFN
best = None; grid = {}
for md in (2, 3, 4):
    for it in (50, 100, 200):
        for l2 in (0.0, 10.0):
            g = HistGradientBoostingClassifier(max_depth=md, max_iter=it, learning_rate=0.05, min_samples_leaf=50, l2_regularization=l2, class_weight="balanced", random_state=0).fit(BF[S["train"]], y[S["train"]])
            p = np.clip(g.predict_proba(BF[S["val"]])[:, 1], 1e-6, 1 - 1e-6); a = roc_auc_score(y[S["val"]], p); grid[f"depth{md}_iter{it}_l2{l2}"] = a
            if best is None or a > best[0]: best = (a, g, (md, it, l2))
p = np.clip(best[1].predict_proba(BF)[:, 1], 1e-6, 1 - 1e-6); SC["R2_breath_HGB"] = np.log(p / (1 - p)); INFO["R2_breath_HGB"] = dict(val_auc=best[0], depth_iter_l2=best[2], val_auc_grid=grid, learning_rate=0.05, min_samples_leaf=50); log("R2", best[2], round(best[0], 4))
SC["F1_band+breath_concat_LR"], INFO["F1_band+breath_concat_LR"], _, _ = lr_fit(np.concatenate([BP, BF], 1), S, "F1 concat")
SC["F2_UBM+breath_concat_LR"], INFO["F2_UBM+breath_concat_LR"], _, _ = lr_fit(np.concatenate([Zmean if pool == "mean" else Zms, BF], 1), S, "F2 concat")
def late(a, b, name):
    best = None; curve = {}
    for w in np.linspace(0, 1, 21):
        sc_ = w * SC[a] + (1 - w) * SC[b]; au = roc_auc_score(y[S["val"]], sc_[S["val"]]); curve[f"{w:.2f}"] = au
        if best is None or au > best[0]: best = (au, w)
    SC[name] = best[1] * SC[a] + (1 - best[1]) * SC[b]; INFO[name] = dict(w_first=float(best[1]), first=a, second=b, val_auc=best[0], val_auc_by_w=curve); log(name, "w", round(best[1], 2), "val AUC", round(best[0], 4))
late("E1_band_LR", "R1_breath_LR", "F1_late_E1+R1"); late("E2_frozen_UBM_LR", "R1_breath_LR", "F2_late_E2+R1")
# ---------------- sensitivity: all eeg_clean windows, Experiment 2 only
SENS = {}
SENS["E0_majority"] = np.zeros(len(y)); s1, i1, _, _ = lr_fit(BP, SE, "E1 (eeg_clean)"); s2m, i2m, _, _ = lr_fit(Zmean, SE, "E2 mean (eeg_clean)"); s2s, i2s, _, _ = lr_fit(Zms, SE, "E2 mean+SD (eeg_clean)")
SENS["E1_band_LR"] = s1; SENS["E2_frozen_UBM_LR_mean"] = s2m; SENS["E2_frozen_UBM_LR_mean_sd"] = s2s; INFO_SENS = dict(E1=i1, E2_mean=i2m, E2_mean_sd=i2s)
# ---------------- evaluation
TEST = sp["test"]; GR = sp["group"]
def auc(yy, s): return float(roc_auc_score(yy, s)) if len(set(yy)) == 2 else float("nan")
def ba(yy, s): return float(balanced_accuracy_score(yy, (s > 0).astype(int))) if len(set(yy)) == 2 else float("nan")
def evaluate(sc, ix, min_per_class=5):
    te = ix["test"]; r = dict(n_windows=int(len(te)), window=dict(auc=auc(y[te], sc[te]), bal_acc=ba(y[te], sc[te])))
    bl = sorted(set(block[te])); bs = np.array([sc[te][block[te] == b].mean() for b in bl]); by = np.array([y[te][block[te] == b][0] for b in bl]); r["block"] = dict(n_blocks=len(bl), n_med=int(by.sum()), auc=auc(by, bs), bal_acc=ba(by, bs))
    pp = {}
    for s in TEST:
        m = te[sub[te] == s]; n1 = int(y[m].sum()); n0 = int(len(m) - n1); ok = n1 >= min_per_class and n0 >= min_per_class
        bb = sorted(set(block[m])); bsc = np.array([sc[m][block[m] == b].mean() for b in bb]); byy = np.array([y[m][block[m] == b][0] for b in bb])
        pp[s] = dict(group=GR[s], n_med=n1, n_think=n0, included=ok, auc=auc(y[m], sc[m]) if ok else None, bal_acc=ba(y[m], sc[m]) if ok else None, block_auc=auc(byy, bsc), n_blocks=len(bb))
    inc = [s for s in TEST if pp[s]["included"]]; r["participants"] = pp; r["n_participants_included"] = len(inc)
    for key in ("auc", "bal_acc"):
        v = np.array([pp[s][key] for s in inc]); r["participant_" + key] = dict(mean=float(v.mean()), sem=float(v.std(ddof=1) / np.sqrt(len(v))), n=len(v), n_gt_chance=int((v > (0.5)).sum()))
        for g in ("meditator", "control"):
            vg = np.array([pp[s][key] for s in inc if GR[s] == g]); r["participant_" + key][g] = dict(mean=float(vg.mean()) if len(vg) else None, n=len(vg), values=vg.round(4).tolist())
        if key == "auc": t1 = stats.ttest_1samp(v, 0.5); r["participant_auc"]["vs_chance_t_p"] = float(t1.pvalue)
    r["subcondition_window_recall"] = {t: float(((sc[te][task[te] == t] > 0).astype(int) == y[te][task[te] == t]).mean()) for t in ("med1breath", "med2", "think1", "think2")}
    r["subcondition_n_windows"] = {t: int((task[te] == t).sum()) for t in ("med1breath", "med2", "think1", "think2")}
    r["subcondition_block_correct"] = {t: [int((bs[i] > 0) == by[i]) for i, b in enumerate(bl) if b.endswith("_" + t)] for t in ("med1breath", "med2", "think1", "think2")}
    r["group_window_auc"] = {g: auc(y[te][np.array([GR[s] == g for s in sub[te]])], sc[te][np.array([GR[s] == g for s in sub[te]])]) for g in ("meditator", "control")}
    r["val_window_auc"] = auc(y[ix["val"]], sc[ix["val"]]); r["val_window_bal_acc"] = ba(y[ix["val"]], sc[ix["val"]]); return r
RES = {k: evaluate(v, S) for k, v in SC.items()}; RES_S = {k: evaluate(v, SE) for k, v in SENS.items()}
for k, r in RES.items(): print(f"{k:28s} win AUC {r['window']['auc']:.3f} BA {r['window']['bal_acc']:.3f} | block AUC {r['block']['auc']:.3f} BA {r['block']['bal_acc']:.3f} | participant AUC {r['participant_auc']['mean']:.3f}±{r['participant_auc']['sem']:.3f} BA {r['participant_bal_acc']['mean']:.3f}±{r['participant_bal_acc']['sem']:.3f} (n={r['participant_auc']['n']}) val AUC {r['val_window_auc']:.3f}", flush=True)
for k, r in RES_S.items(): print(f"SENS {k:26s} win AUC {r['window']['auc']:.3f} BA {r['window']['bal_acc']:.3f} | block AUC {r['block']['auc']:.3f} BA {r['block']['bal_acc']:.3f} | participant AUC {r['participant_auc']['mean']:.3f}±{r['participant_auc']['sem']:.3f} (n={r['participant_auc']['n']})", flush=True)
# ---------------- paired tests across test participants (within-participant window AUC / balanced accuracy)
def paired(a, b, key):
    inc = [s for s in TEST if RES[a]["participants"][s]["included"]]; va = np.array([RES[a]["participants"][s][key] for s in inc]); vb = np.array([RES[b]["participants"][s][key] for s in inc]); d = va - vb
    return dict(n=len(d), mean_diff=float(d.mean()), sem_diff=float(d.std(ddof=1) / np.sqrt(len(d))), n_a_greater=int((d > 0).sum()), p_t=float(stats.ttest_rel(va, vb).pvalue), p_wilcoxon=float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
PAIRS = [("E2_frozen_UBM_LR", "E1_band_LR"), ("R1_breath_LR", "E1_band_LR"), ("R1_breath_LR", "E2_frozen_UBM_LR"), ("R2_breath_HGB", "E1_band_LR"), ("R2_breath_HGB", "E2_frozen_UBM_LR"), ("F2_UBM+breath_concat_LR", "E2_frozen_UBM_LR"), ("F2_UBM+breath_concat_LR", "R1_breath_LR"),
         ("F2_late_E2+R1", "E2_frozen_UBM_LR"), ("F2_late_E2+R1", "R1_breath_LR"), ("F1_late_E1+R1", "E1_band_LR"), ("F1_late_E1+R1", "R1_breath_LR"), ("F1_band+breath_concat_LR", "E1_band_LR")]
PT = {f"{a} - {b}": {key: paired(a, b, key) for key in ("auc", "bal_acc")} for a, b in PAIRS}
for k, v in PT.items(): print(k, "AUC diff %.3f ± %.3f p_t %.3f p_w %.3f | BA diff %.3f p_t %.3f" % (v["auc"]["mean_diff"], v["auc"]["sem_diff"], v["auc"]["p_t"], v["auc"]["p_wilcoxon"], v["bal_acc"]["mean_diff"], v["bal_acc"]["p_t"]))
# ---------------- breathing feature analysis (participant-level standardized effects; univariate AUC; R1 weights)
mu = BF[S["train"]].mean(0); sdv = BF[S["train"]].std(0); Zb = (BF - mu) / sdv; FE = {}
def part_effect(split_name):
    ix = S[split_name]; out = {}
    for j, nm in enumerate(BFN):
        d = []
        for s in sorted(set(sub[ix])):
            m = ix[sub[ix] == s]
            if y[m].sum() >= 5 and (1 - y[m]).sum() >= 5: d.append(Zb[m][y[m] == 1, j].mean() - Zb[m][y[m] == 0, j].mean())
        d = np.array(d); out[nm] = dict(mean=float(d.mean()), sem=float(d.std(ddof=1) / np.sqrt(len(d))), n=len(d), p_t=float(stats.ttest_1samp(d, 0).pvalue), n_pos=int((d > 0).sum()))
    return out
FE["participant_effect_train"] = part_effect("train"); FE["participant_effect_val"] = part_effect("val"); FE["participant_effect_test"] = part_effect("test")
FE["univariate_auc_pooled"] = {sn: {nm: auc(y[S[sn]], BF[S[sn]][:, j]) for j, nm in enumerate(BFN)} for sn in ("train", "val", "test")}
FE["R1_standardised_weights"] = dict(zip(BFN, r1m.coef_[0].round(4).tolist())); FE["window_mean_by_class_train_raw"] = {nm: dict(med=float(BF[S["train"]][y[S["train"]] == 1, j].mean()), think=float(BF[S["train"]][y[S["train"]] == 0, j].mean())) for j, nm in enumerate(BFN)}
for nm in BFN: print(f"{nm:24s} train part. effect {FE['participant_effect_train'][nm]['mean']:+.3f}±{FE['participant_effect_train'][nm]['sem']:.3f} (p {FE['participant_effect_train'][nm]['p_t']:.3f}) test {FE['participant_effect_test'][nm]['mean']:+.3f} | uni AUC train {FE['univariate_auc_pooled']['train'][nm]:.3f} test {FE['univariate_auc_pooled']['test'][nm]:.3f} | R1 w {FE['R1_standardised_weights'][nm]:+.3f}")
# class balance of the primary windows
CB = {k: dict(n=int(len(v)), n_med=int(y[v].sum()), n_think=int(len(v) - y[v].sum()), frac_med=float(y[v].mean()), by_task={t: int((task[v] == t).sum()) for t in ("med1breath", "med2", "think1", "think2")}) for k, v in S.items()}
CBS = {k: dict(n=int(len(v)), n_med=int(y[v].sum()), n_think=int(len(v) - y[v].sum()), frac_med=float(y[v].mean())) for k, v in SE.items()}
json.dump(dict(description=__doc__, window_note="prepped_clean windows are 8 s (16 patches of 0.5 s), not 16 s (32 patches).", class_balance_primary=CB, class_balance_eeg_clean=CBS, info=INFO, info_sensitivity=INFO_SENS, results=RES, sensitivity_eeg_clean=RES_S, paired_tests=PT,
               breathing_features=FE, test_participants=TEST, runtime_s=round(time.time() - T0, 1)), open("results/exp23_stage1_baselines.json", "w"), indent=1)
np.savez_compressed("results/exp23_stage1_scores.npz", idx_test=S["test"], idx_val=S["val"], idx_train=S["train"], y=y, sub=sub, task=task, block=block, start=F["start"], **{k: v for k, v in SC.items()})
log("saved")
