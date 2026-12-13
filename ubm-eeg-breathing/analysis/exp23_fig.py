"""Figures for Experiments 2/3 Stage 1.  Run from ~/fm-finetune/ubm after exp23_models.py."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open("results/exp23_stage1_baselines.json")); Z = np.load("results/exp23_stage1_scores.npz"); res = R["results"]; TEST = R["test_participants"]
ORDER = [("E1_band_LR", "E1\nEEG band power\n+ LR"), ("E2_frozen_UBM_LR", "E2\nfrozen UBM\n+ LR"), ("R1_breath_LR", "R1\nbreathing\n+ LR"), ("R2_breath_HGB", "R2\nbreathing\n+ boosted trees"), ("F1_band+breath_concat_LR", "F1a\nband power +\nbreathing (concat)"),
         ("F1_late_E1+R1", "F1b\nlate fusion\nE1 + R1"), ("F2_UBM+breath_concat_LR", "F2a\nfrozen UBM +\nbreathing (concat)"), ("F2_late_E2+R1", "F2b\nlate fusion\nE2 + R1")]
fig, ax = plt.subplots(figsize=(13, 6.2)); rng = np.random.RandomState(0); col = {"E": "C0", "R": "C1", "F": "C2"}
for i, (k, lab) in enumerate(ORDER):
    r = res[k]; pa = r["participant_auc"]; ax.bar(i, pa["mean"], 0.62, yerr=pa["sem"], capsize=4, color=col[k[0]], alpha=0.55, zorder=2)
    for s in TEST:
        p = r["participants"][s]
        if p["included"]: ax.scatter(i + rng.uniform(-0.2, 0.2), p["auc"], s=22, c=("k" if p["group"] == "meditator" else "limegreen"), edgecolor="w", lw=0.4, zorder=3)
    ax.scatter(i, r["block"]["auc"], marker="D", s=55, c="red", edgecolor="k", zorder=4)
ax.axhline(0.5, color="k", ls="--", lw=1); ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([l for _, l in ORDER], fontsize=8); ax.set_ylim(0, 1.05)
ax.set_ylabel("Within-participant ROC-AUC, meditation vs thinking\n(higher = better; 0.5 = chance)")
ax.scatter([], [], c="k", s=22, label="test meditator (one dot per participant)"); ax.scatter([], [], c="limegreen", s=22, label="test control"); ax.scatter([], [], marker="D", c="red", edgecolor="k", s=55, label="block-level AUC (43 test blocks with clean windows)")
from matplotlib.patches import Patch; h, l = ax.get_legend_handles_labels(); h += [Patch(color="C0", alpha=0.55), Patch(color="C1", alpha=0.55), Patch(color="C2", alpha=0.55)]; l += ["Experiment 2: EEG only", "Experiment 3: breathing only", "Experiment 3: fusion (breathing + EEG)"]
ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=8, frameon=False)
n = res["E1_band_LR"]["participant_auc"]["n"]; ax.set_title(f"Stage 1 baselines: bars = mean ± SEM over {n} held-out test participants with ≥5 clean windows of each class (sub-005 has only 3 thinking windows and is excluded);\neeg_clean & resp_clean windows, 8-s windows; train 48 / validation 11 / test 11 participants", fontsize=9)
fig.tight_layout(); fig.savefig("figs/exp23_baselines_comparison.png", dpi=150, bbox_inches="tight"); plt.close(fig)
# ---------- breathing features
FE = R["breathing_features"]; names = list(FE["participant_effect_train"].keys()); order = sorted(names, key=lambda n: FE["participant_effect_train"][n]["mean"])
fig, axs = plt.subplots(1, 2, figsize=(15, 6.3), gridspec_kw=dict(width_ratios=[1, 1.35]))
ax = axs[0]; y = np.arange(len(order))
ax.barh(y - 0.2, [FE["participant_effect_train"][n]["mean"] for n in order], 0.38, xerr=[FE["participant_effect_train"][n]["sem"] for n in order], color="C0", alpha=0.7, label=f"train participants (n = {FE['participant_effect_train'][order[0]]['n']})", capsize=2)
ax.barh(y + 0.2, [FE["participant_effect_test"][n]["mean"] for n in order], 0.38, xerr=[FE["participant_effect_test"][n]["sem"] for n in order], color="C3", alpha=0.7, label=f"test participants (n = {FE['participant_effect_test'][order[0]]['n']})", capsize=2)
ax.axvline(0, color="k", lw=0.8); ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8); ax.set_xlabel("Within-participant effect: mean(meditation) − mean(thinking), in training-set SD units\n(positive = higher during meditation; bars = mean ± SEM over participants)", fontsize=9)
ax.set_title("Which breathing features differ between meditation and thinking?", fontsize=10); ax.legend(fontsize=8, loc="lower right")
sc = {k: Z[k] for k in ("E2_frozen_UBM_LR", "R1_breath_LR", "F2_late_E2+R1")}; y_ = Z["y"]; sub = Z["sub"]; block = Z["block"]; task = Z["task"]; start = Z["start"]; te = Z["idx_test"]
cands = [s for s in TEST if res["F2_late_E2+R1"]["participants"][s]["included"]]; a = {s: res["F2_late_E2+R1"]["participants"][s]["auc"] for s in cands}; srt = sorted(cands, key=lambda s: a[s]); pick = [srt[-1], srt[len(srt) // 2]]
ax = axs[1]; ax.axis("off"); sub_axs = [ax.inset_axes([0, 0.62, 1, 0.33]), ax.inset_axes([0, 0.12, 1, 0.33])]
for sa, s in zip(sub_axs, pick):
    m = te[sub[te] == s]; order_t = {"med1breath": 0, "med2": 1, "think1": 2, "think2": 3}; m = m[np.lexsort((start[m], [order_t[t] for t in task[m]]))]; x = np.arange(len(m))
    for xi, i in zip(x, m): sa.axvspan(xi - 0.5, xi + 0.5, color=("0.85" if y_[i] == 1 else "white"), lw=0)
    for k, c, lab in (("E2_frozen_UBM_LR", "C0", "E2 frozen UBM"), ("R1_breath_LR", "C1", "R1 breathing"), ("F2_late_E2+R1", "C2", "F2b late fusion")):
        p = 1 / (1 + np.exp(-sc[k][m])); sa.plot(x, p, c, lw=1, marker=".", ms=3, label=lab, alpha=0.9)
    b = np.where(np.diff([order_t[t] for t in task[m]]) != 0)[0]
    for bi in b: sa.axvline(bi + 0.5, color="k", lw=0.6)
    sa.axhline(0.5, color="k", ls=":", lw=0.8); sa.set_ylim(-0.02, 1.02); sa.set_ylabel("Predicted P(meditation)"); sa.set_title(f"{s} ({res['E1_band_LR']['participants'][s]['group']}), F2b within-participant AUC = {a[s]:.2f}", fontsize=9)
    sa.set_xlabel("clean 8-s windows, ordered med1breath | med2 | think1 | think2, then by time (grey = true meditation, white = true thinking)", fontsize=8)
sub_axs[0].legend(fontsize=7, loc="lower right", ncol=3)
fig.suptitle("Stage 1: breathing features (left) and predicted probability of meditation for two held-out participants (right; best and median F2b participant)", fontsize=10); fig.tight_layout(); fig.savefig("figs/exp23_breathing_features.png", dpi=150, bbox_inches="tight")
