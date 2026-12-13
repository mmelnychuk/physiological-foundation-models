"""Experiments 2/3 Stage 2: (a) evaluation of E3 = LoRA-fine-tuned universal-brain-small (train_exp2_lora.py); (b) longer-span breathing models; (c) updated Experiment 3 fusion at block level.
Run from ~/fm-finetune/ubm after train_exp2_lora.py and exp23_breath_spans.py.  All scalers/models fit on the 48 training participants, all choices (C, fusion weight, best span) on the 11 validation participants; test = 11 held-out participants.
Block-level scores = mean logit over the block's windows/spans.  Participant-level comparison across span models uses the within-participant BLOCK-level AUC (2 meditation vs 2 thinking blocks: values 0, .25, .5, .75, 1) on blocks scored by every compared model.
Writes results/exp23_stage2.json and results/exp23_stage2_scores.npz."""
import json, os, numpy as np
LPATH = os.environ.get("LORA_PREDS", "results/exp2_lora_preds.npz"); OUTP = os.environ.get("OUT_PREFIX", "results/exp23_stage2")
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
sp = json.load(open("splits/all70_stratified_split.json")); TEST = sp["test"]; GR = sp["group"]
F = np.load("results/exp23_features.npz"); S1 = np.load("results/exp23_stage1_scores.npz"); L = np.load(LPATH); E = np.load("results/exp23_frozen_ubm_emb.npz")
for k in ("sub", "task", "start", "win"): assert (F[k] == L[k]).all()
y = F["y"].astype(int); split = F["split"]; sub = F["sub"]; task = F["task"]; block = F["block"]; both = F["both"]; N = len(y)
SCW = {"E1_band_LR": S1["E1_band_LR"], "E2_frozen_UBM_LR": S1["E2_frozen_UBM_LR"], "R1_breath_LR_8s": S1["R1_breath_LR"], "E3_lora_UBM": L["logit"]}
S = {k: np.where((split == k) & both)[0] for k in ("train", "val", "test")}; SE = {k: np.where(split == k)[0] for k in ("val", "test")}
assert np.isfinite(L["logit"][S["test"]]).all() and np.isfinite(L["logit"][SE["test"]]).all() and np.isfinite(L["logit"][SE["val"]]).all()
def auc(a, s): return float(roc_auc_score(a, s)) if len(set(a)) == 2 else float("nan")
def ba(a, s): return float(balanced_accuracy_score(a, (np.asarray(s) > 0).astype(int))) if len(set(a)) == 2 else float("nan")
def msem(v): v = np.asarray(v, float); return dict(mean=float(v.mean()), sem=float(v.std(ddof=1) / np.sqrt(len(v))), n=int(len(v)), values=v.round(4).tolist())
# ======================= (a) E3 at window / block / participant level (same protocol as Stage 1)
def eval_windows(sc, te):
    r = dict(window=dict(auc=auc(y[te], sc[te]), bal_acc=ba(y[te], sc[te]), n=int(len(te))))
    bl = sorted(set(block[te])); bs = np.array([sc[te][block[te] == b].mean() for b in bl]); by = np.array([y[te][block[te] == b][0] for b in bl]); r["block"] = dict(auc=auc(by, bs), bal_acc=ba(by, bs), n=len(bl))
    pp = {}
    for s in TEST:
        m = te[sub[te] == s]; n1 = int(y[m].sum()); n0 = len(m) - n1
        pp[s] = dict(group=GR[s], n_med=n1, n_think=n0, included=bool(n1 >= 5 and n0 >= 5), auc=auc(y[m], sc[m]) if n1 >= 5 and n0 >= 5 else None, bal_acc=ba(y[m], sc[m]) if n1 >= 5 and n0 >= 5 else None)
    inc = [s for s in TEST if pp[s]["included"]]; r["participants"] = pp
    r["participant_auc"] = msem([pp[s]["auc"] for s in inc]); r["participant_bal_acc"] = msem([pp[s]["bal_acc"] for s in inc]); r["participant_auc"]["vs_chance_t_p"] = float(stats.ttest_1samp(r["participant_auc"]["values"], 0.5).pvalue)
    for g in ("meditator", "control"): r["participant_auc"][g] = msem([pp[s]["auc"] for s in inc if GR[s] == g]) if sum(GR[s] == g for s in inc) > 1 else [pp[s]["auc"] for s in inc if GR[s] == g]
    r["subcondition_window_recall"] = {t: float(((sc[te][task[te] == t] > 0).astype(int) == y[te][task[te] == t]).mean()) for t in ("med1breath", "med2", "think1", "think2")}
    return r
A = {k: eval_windows(v, S["test"]) for k, v in SCW.items()}; A_sens = eval_windows(SCW["E3_lora_UBM"], SE["test"])
A["E3_lora_UBM"]["val_window"] = dict(auc=auc(y[S["val"]], SCW["E3_lora_UBM"][S["val"]]), bal_acc=ba(y[S["val"]], SCW["E3_lora_UBM"][S["val"]]))
def paired_vals(va, vb):
    va = np.asarray(va, float); vb = np.asarray(vb, float); d = va - vb
    return dict(n=int(len(d)), mean_diff=float(d.mean()), sem_diff=float(d.std(ddof=1) / np.sqrt(len(d))), n_first_greater=int((d > 0).sum()), n_ties=int((d == 0).sum()), p_t=float(stats.ttest_rel(va, vb).pvalue) if np.any(d != 0) else 1.0, p_wilcoxon=float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
inc10 = [s for s in TEST if A["E1_band_LR"]["participants"][s]["included"]]
PA = {f"E3_lora_UBM - {b}": {m: paired_vals([A["E3_lora_UBM"]["participants"][s][m] for s in inc10], [A[b]["participants"][s][m] for s in inc10]) for m in ("auc", "bal_acc")} for b in ("E1_band_LR", "E2_frozen_UBM_LR", "R1_breath_LR_8s")}
print("E3 window AUC %.3f BA %.3f | block AUC %.3f BA %.3f | participant AUC %.3f ± %.3f BA %.3f ± %.3f | val AUC %.3f" % (A["E3_lora_UBM"]["window"]["auc"], A["E3_lora_UBM"]["window"]["bal_acc"], A["E3_lora_UBM"]["block"]["auc"], A["E3_lora_UBM"]["block"]["bal_acc"], A["E3_lora_UBM"]["participant_auc"]["mean"], A["E3_lora_UBM"]["participant_auc"]["sem"], A["E3_lora_UBM"]["participant_bal_acc"]["mean"], A["E3_lora_UBM"]["participant_bal_acc"]["sem"], A["E3_lora_UBM"]["val_window"]["auc"]))
print("E3 sensitivity (eeg_clean): window AUC %.3f block AUC %.3f participant AUC %.3f ± %.3f (n=%d)" % (A_sens["window"]["auc"], A_sens["block"]["auc"], A_sens["participant_auc"]["mean"], A_sens["participant_auc"]["sem"], A_sens["participant_auc"]["n"]))
for k, v in PA.items(): print(k, "AUC diff %.3f ± %.3f p_t %.3f p_w %.3f" % (v["auc"]["mean_diff"], v["auc"]["sem_diff"], v["auc"]["p_t"], v["auc"]["p_wilcoxon"]))
# ======================= (b) longer-span breathing models
B = np.load("results/exp23_breath_spans.npz"); NAMES = list(B["names"]); CS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3, 10]
def fit_lr(X, ytr_idx, yv_idx, yy):
    med = np.nanmedian(X[ytr_idx], 0); X = np.where(np.isnan(X), med, X); sc = StandardScaler().fit(X[ytr_idx]); Xs = sc.transform(X); best = None; curve = {}
    for C in CS:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(Xs[ytr_idx], yy[ytr_idx]); a = auc(yy[yv_idx], m.decision_function(Xs[yv_idx])); curve[str(C)] = a
        if best is None or a > best[0]: best = (a, C, m)
    return best[2].decision_function(Xs), dict(C=best[1], val_auc=best[0], val_auc_by_C=curve, n_train=int(len(ytr_idx)), n_val=int(len(yv_idx)), n_imputed=int(np.isnan(np.load("results/exp23_breath_spans.npz")["full_F"]).sum()) if False else None), best[2], Xs
BLOCKSC = {}   # model -> {block: score}
INFO = {}; SPAN = {}
for k in ("s32", "s64", "p32", "p64", "full"):
    Xk = B[f"{k}_F"].astype(np.float64); yk = B[f"{k}_y"].astype(int); spk = B[f"{k}_split"]; bk = B[f"{k}_block"]; tr = np.where(spk == "train")[0]; va = np.where(spk == "val")[0]; te = np.where(spk == "test")[0]
    sc, info, m, Xs = fit_lr(Xk, tr, va, yk); info.update(n_nan=int(np.isnan(Xk).sum()), n_spans={a: int((spk == a).sum()) for a in ("train", "val", "test")}, span_auc_test=auc(yk[te], sc[te]), span_bal_acc_test=ba(yk[te], sc[te]), weights=dict(zip(NAMES, m.coef_[0].round(4).tolist())))
    INFO[f"B_{k}"] = info; BLOCKSC[f"B_{k}"] = {b: float(sc[bk == b].mean()) for b in set(bk)}; SPAN[k] = dict(score=sc, y=yk, split=spk, block=bk, sub=B[f"{k}_sub"], Xs=Xs)
    print(f"B_{k}: C {info['C']} val span AUC {info['val_auc']:.3f} | test span AUC {info['span_auc_test']:.3f} n spans {info['n_spans']}")
for k, v in SCW.items():
    for nm, ix in (("", S), ):
        BLOCKSC[k] = {b: float(v[ix["train"]][block[ix["train"]] == b].mean()) for b in set(block[ix["train"]])} if k != "E3_lora_UBM" else {}
        for sname in ("val", "test"):
            ii = ix[sname]; BLOCKSC[k].update({b: float(v[ii][block[ii] == b].mean()) for b in set(block[ii])})
BY = {}; BSPLIT = {}; BSUB = {}
for b in set(block): i = np.where(block == b)[0][0]; BY[b] = int(y[i]); BSPLIT[b] = split[i]; BSUB[b] = sub[i]
for k in ("s32", "s64", "p32", "p64", "full"):
    for b in set(SPAN[k]["block"]):
        i = np.where(SPAN[k]["block"] == b)[0][0]; BY.setdefault(b, int(SPAN[k]["y"][i])); BSPLIT.setdefault(b, SPAN[k]["split"][i]); BSUB.setdefault(b, SPAN[k]["sub"][i])
TEST43 = sorted(set(block[S["test"]])); VAL_B = sorted(set(block[S["val"]]))
def block_eval(models, blocks):
    common = [b for b in blocks if all(b in BLOCKSC[m] for m in models)]; out = dict(n_blocks=len(common), blocks=common, models={})
    yy = np.array([BY[b] for b in common])
    for m in models:
        s = np.array([BLOCKSC[m][b] for b in common]); pp = {}
        for p in TEST:
            bb = [i for i, b in enumerate(common) if BSUB[b] == p]
            if len(set(yy[bb])) == 2: pp[p] = auc(yy[bb], s[bb])
        out["models"][m] = dict(block_auc=auc(yy, s), block_bal_acc=ba(yy, s), participant_block_auc=pp)
    ps = [p for p in TEST if all(p in out["models"][m]["participant_block_auc"] for m in models) and p in inc10]; out["participants_used"] = ps
    for m in models: out["models"][m]["participant_block_auc_summary"] = msem([out["models"][m]["participant_block_auc"][p] for p in ps])
    return out
SPANMODELS = ["R1_breath_LR_8s", "B_p32", "B_p64", "B_full"]
CMP_COMMON = block_eval(SPANMODELS + ["E1_band_LR", "E2_frozen_UBM_LR", "E3_lora_UBM"], TEST43)
CMP_OWN = {m: block_eval([m], TEST43) for m in SPANMODELS + ["B_s32", "B_s64", "E1_band_LR", "E2_frozen_UBM_LR", "E3_lora_UBM"]}
print("common test blocks", CMP_COMMON["n_blocks"], "participants", len(CMP_COMMON["participants_used"]))
for m, r in CMP_COMMON["models"].items(): print(f"  {m:20s} block AUC {r['block_auc']:.3f} BA {r['block_bal_acc']:.3f} | participant block-AUC {r['participant_block_auc_summary']['mean']:.3f} ± {r['participant_block_auc_summary']['sem']:.3f} | own-coverage blocks {CMP_OWN[m]['n_blocks']} AUC {CMP_OWN[m]['models'][m]['block_auc']:.3f}")
for m in ("B_s32", "B_s64"): print(f"  {m:20s} own coverage blocks {CMP_OWN[m]['n_blocks']} block AUC {CMP_OWN[m]['models'][m]['block_auc']:.3f}")
# validation block AUC for choosing the best longer-span breathing model (p32 / p64 / full)
VALB = {m: auc(np.array([BY[b] for b in VAL_B if b in BLOCKSC[m]]), np.array([BLOCKSC[m][b] for b in VAL_B if b in BLOCKSC[m]])) for m in ("B_p32", "B_p64", "B_full", "R1_breath_LR_8s", "E1_band_LR", "E2_frozen_UBM_LR", "E3_lora_UBM")}
best_b = max(("B_p32", "B_p64", "B_full"), key=lambda m: VALB[m]); print("validation block AUC", {k: round(v, 3) for k, v in VALB.items()}, "-> best longer-span breathing", best_b)
# ======================= (c) block-level fusion
FUS = {}
for e in ("E1_band_LR", "E2_frozen_UBM_LR", "E3_lora_UBM"):
    vb = [b for b in VAL_B if b in BLOCKSC[e] and b in BLOCKSC[best_b]]; yv = np.array([BY[b] for b in vb]); best = None; curve = {}
    for w in np.linspace(0, 1, 21):
        a = auc(yv, np.array([w * BLOCKSC[e][b] + (1 - w) * BLOCKSC[best_b][b] for b in vb])); curve[f"{w:.2f}"] = a
        if best is None or a > best[0]: best = (a, w)
    name = f"FL_{e.split('_')[0]}+{best_b}"; w = best[1]; BLOCKSC[name] = {b: w * BLOCKSC[e][b] + (1 - w) * BLOCKSC[best_b][b] for b in BLOCKSC[e] if b in BLOCKSC[best_b]}; FUS[name] = dict(type="late", eeg=e, breath=best_b, w_eeg=float(w), val_block_auc=best[0], val_auc_by_w=curve, n_val_blocks=len(vb))
# block-level concatenation: block-mean EEG features (E1 band power / E2 embedding over the block's eeg_clean & resp_clean windows) + block breathing features of best_b (mean over spans)
Zmean = E["emb"].astype(np.float32).mean(1); kb = best_b[2:]
BFB = {b: np.nanmean(B[f"{kb}_F"][B[f"{kb}_block"] == b], 0) for b in set(B[f"{kb}_block"])}
for e, X in (("E1", F["bp"]), ("E2", Zmean)):
    bl = sorted(b for b in set(block[both]) if b in BFB); M_ = np.array([np.concatenate([X[both & (block == b)].mean(0), BFB[b]]) for b in bl]); yb = np.array([BY[b] for b in bl]); spb = np.array([BSPLIT[b] for b in bl])
    tr = np.where(spb == "train")[0]; va = np.where(spb == "val")[0]; sc, info, _, _ = fit_lr(M_, tr, va, yb); name = f"FC_{e}+{best_b}"; BLOCKSC[name] = dict(zip(bl, sc.tolist())); FUS[name] = dict(type="concat (block level)", n_features=int(M_.shape[1]), **{k: v for k, v in info.items() if k != "n_imputed"})
FUSMODELS = list(FUS.keys())
CMP_F = block_eval([best_b, "E1_band_LR", "E2_frozen_UBM_LR", "E3_lora_UBM"] + FUSMODELS, TEST43)
print("fusion comparison: blocks", CMP_F["n_blocks"], "participants", len(CMP_F["participants_used"]))
for m, r in CMP_F["models"].items(): print(f"  {m:32s} block AUC {r['block_auc']:.3f} BA {r['block_bal_acc']:.3f} | participant block-AUC {r['participant_block_auc_summary']['mean']:.3f} ± {r['participant_block_auc_summary']['sem']:.3f}" + (f" | w_eeg {FUS[m]['w_eeg']:.2f}" if m in FUS and 'w_eeg' in FUS[m] else ""))
PF = {}
for f_ in FUSMODELS:
    for other in (FUS[f_].get("eeg", "E1_band_LR" if "E1" in f_ else "E2_frozen_UBM_LR"), best_b):
        ps = CMP_F["participants_used"]; PF[f"{f_} - {other}"] = paired_vals([CMP_F["models"][f_]["participant_block_auc"][p] for p in ps], [CMP_F["models"][other]["participant_block_auc"][p] for p in ps])
PS = {}
for a_, b_ in (("B_p32", "R1_breath_LR_8s"), ("B_p64", "R1_breath_LR_8s"), ("B_full", "R1_breath_LR_8s"), (best_b, "E3_lora_UBM")):
    ps = CMP_COMMON["participants_used"]; PS[f"{a_} - {b_}"] = paired_vals([CMP_COMMON["models"][a_]["participant_block_auc"][p] for p in ps], [CMP_COMMON["models"][b_]["participant_block_auc"][p] for p in ps])
for k, v in {**PS, **PF}.items(): print(k, "participant block-AUC diff %.3f ± %.3f (n=%d, ties %d) p_t %.3f p_w %.3f" % (v["mean_diff"], v["sem_diff"], v["n"], v["n_ties"], v["p_t"], v["p_wilcoxon"]))
# feature effects for the longer spans (participant-level, training-set SD units)
FE = {}
for k in ("p64", "full"):
    Xs = SPAN[k]["Xs"]; yk = SPAN[k]["y"]; sk = SPAN[k]["sub"]; spk = SPAN[k]["split"]; FE[k] = {}
    for sn in ("train", "test"):
        FE[k][sn] = {}
        for j, nm in enumerate(NAMES):
            d = [Xs[(sk == p) & (yk == 1), j].mean() - Xs[(sk == p) & (yk == 0), j].mean() for p in sorted(set(sk[spk == sn])) if ((sk == p) & (yk == 1)).sum() and ((sk == p) & (yk == 0)).sum()]
            FE[k][sn][nm] = dict(**msem(d), p_t=float(stats.ttest_1samp(d, 0).pvalue))
for nm in NAMES: print(f"{nm:20s} full-block effect train {FE['full']['train'][nm]['mean']:+.3f} ± {FE['full']['train'][nm]['sem']:.3f} (p {FE['full']['train'][nm]['p_t']:.3f}, n {FE['full']['train'][nm]['n']}) test {FE['full']['test'][nm]['mean']:+.3f} | p64 train {FE['p64']['train'][nm]['mean']:+.3f} (p {FE['p64']['train'][nm]['p_t']:.3f})")
json.dump(dict(description=__doc__, E3=dict(test=A["E3_lora_UBM"], sensitivity_eeg_clean=A_sens, paired=PA, reference_stage1_same_protocol={k: A[k] for k in ("E1_band_LR", "E2_frozen_UBM_LR", "R1_breath_LR_8s")}),
               breath_span_models=INFO, span_definitions="see exp23_breath_spans.py", comparison_common_blocks=CMP_COMMON, comparison_own_coverage={m: dict(n_blocks=v["n_blocks"], **v["models"][m]) for m, v in CMP_OWN.items()},
               validation_block_auc=VALB, best_longer_breath=best_b, fusion=FUS, comparison_fusion=CMP_F, paired_span=PS, paired_fusion=PF, feature_effects=FE, feature_names=NAMES), open(OUTP + ".json", "w"), indent=1, default=float)
np.savez_compressed(OUTP + "_scores.npz", blocks=np.array(sorted(BY)), **{m: np.array([BLOCKSC[m].get(b, np.nan) for b in sorted(BY)]) for m in BLOCKSC}, block_y=np.array([BY[b] for b in sorted(BY)]), block_split=np.array([BSPLIT[b] for b in sorted(BY)]), block_sub=np.array([BSUB[b] for b in sorted(BY)]))
print("saved")
