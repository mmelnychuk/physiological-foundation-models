"""Figures for Experiments 2/3 Stage 2.  Run from ~/fm-finetune/ubm after exp23_stage2.py.  Env OUT_PREFIX (default results/exp23_stage2), FIG_SUFFIX (default '')."""
import json, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
OUTP = os.environ.get("OUT_PREFIX", "results/exp23_stage2"); SUF = os.environ.get("FIG_SUFFIX", "")
R = json.load(open(OUTP + ".json")); Z = np.load(OUTP + "_scores.npz"); sp = json.load(open("splits/all70_stratified_split.json")); TEST = sp["test"]; GR = sp["group"]
E3 = R["E3"]; ref = E3["reference_stage1_same_protocol"]; best_b = R["best_longer_breath"]
fig, axs = plt.subplots(1, 2, figsize=(16, 6.6), gridspec_kw=dict(width_ratios=[1, 1.9])); rng = np.random.RandomState(0)
def dots(ax, i, vals_by_sub):
    for s, v in vals_by_sub.items():
        if v is not None: ax.scatter(i + rng.uniform(-0.18, 0.18), v, s=22, c=("k" if GR[s] == "meditator" else "limegreen"), edgecolor="w", lw=0.4, zorder=3)
ax = axs[0]; W = [("E1_band_LR", "E1\nEEG band power", "C0", ref["E1_band_LR"]), ("E2_frozen_UBM_LR", "E2\nfrozen UBM", "C0", ref["E2_frozen_UBM_LR"]), ("E3_lora_UBM", "E3\nLoRA UBM", "C3", E3["test"]), ("R1_breath_LR_8s", "R1\nbreathing 8 s", "C1", ref["R1_breath_LR_8s"])]
for i, (k, lab, c, r) in enumerate(W):
    ax.bar(i, r["participant_auc"]["mean"], 0.62, yerr=r["participant_auc"]["sem"], capsize=4, color=c, alpha=0.55, zorder=2); dots(ax, i, {s: p["auc"] for s, p in r["participants"].items() if p["included"]})
    ax.scatter(i, r["block"]["auc"], marker="D", s=55, c="red", edgecolor="k", zorder=4)
ax.set_xticks(range(len(W))); ax.set_xticklabels([w[1] for w in W], fontsize=8); ax.axhline(0.5, color="k", ls="--", lw=1); ax.set_ylim(-0.02, 1.05)
ax.set_ylabel("ROC-AUC, meditation vs thinking (higher = better; 0.5 = chance)"); ax.set_title("A. Window-level models (8-s windows)\nbars: within-participant window AUC, mean ± SEM over 10 test participants\ndiamond: block-level AUC (43 test blocks)", fontsize=9)
ax = axs[1]; C = R["comparison_fusion"]; ms = list(C["models"].keys()); lab = {"E1_band_LR": "E1\nEEG band\npower", "E2_frozen_UBM_LR": "E2\nfrozen UBM", "E3_lora_UBM": "E3\nLoRA UBM", best_b: f"{best_b[2:]}\nbreathing\n({'full block' if best_b == 'B_full' else best_b[3:] + ' s pooled'})"}
for m in ms:
    if m.startswith("FL_"): lab[m] = f"late fusion\n{m[3:5]} + breathing\n(w_EEG = {R['fusion'][m]['w_eeg']:.2f})"
    if m.startswith("FC_"): lab[m] = f"concat\n{m[3:5]} + breathing\n(block level)"
cols = {m: ("C3" if m == "E3_lora_UBM" else "C0" if m.startswith("E") else "C1" if m == best_b else "C2") for m in ms}
for i, m in enumerate(ms):
    r = C["models"][m]; su = r["participant_block_auc_summary"]; ax.bar(i, su["mean"], 0.62, yerr=su["sem"], capsize=4, color=cols[m], alpha=0.55, zorder=2)
    dots(ax, i, {s: r["participant_block_auc"].get(s) for s in C["participants_used"]}); ax.scatter(i, r["block_auc"], marker="D", s=55, c="red", edgecolor="k", zorder=4)
ax.set_xticks(range(len(ms))); ax.set_xticklabels([lab[m] for m in ms], fontsize=7.5); ax.axhline(0.5, color="k", ls="--", lw=1); ax.set_ylim(-0.02, 1.05)
ax.set_ylabel("ROC-AUC, meditation vs thinking (higher = better; 0.5 = chance)"); ax.set_title(f"B. Block-level models and updated Experiment 3 fusion ({C['n_blocks']} test blocks)\nbars: within-participant block AUC (2 meditation vs 2 thinking blocks; values 0–1 in steps of 0.25), mean ± SEM over {len(C['participants_used'])} participants\ndiamond: block-level AUC pooled over all test blocks", fontsize=9)
h = [Line2D([], [], marker="o", ls="", c="k", label="test meditator"), Line2D([], [], marker="o", ls="", c="limegreen", label="test control"), Line2D([], [], marker="D", ls="", c="red", markeredgecolor="k", label="block-level AUC (pooled)"),
     Patch(color="C0", alpha=0.55, label="EEG only (Experiment 2)"), Patch(color="C3", alpha=0.55, label="EEG, LoRA fine-tuned (Experiment 2)"), Patch(color="C1", alpha=0.55, label="breathing only (Experiment 3)"), Patch(color="C2", alpha=0.55, label="fusion (Experiment 3)")]
fig.legend(handles=h, loc="lower center", ncol=7, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02)); fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f"figs/exp23_stage2_comparison{SUF}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
# ---------- longer breathing windows
fig, axs = plt.subplots(1, 3, figsize=(18, 6.2), gridspec_kw=dict(width_ratios=[1, 1.1, 1.3])); ax = axs[0]
CC = R["comparison_common_blocks"]; spans = [("R1_breath_LR_8s", "8 s"), ("B_p32", "32 s\n(pooled)"), ("B_p64", "64 s\n(pooled)"), ("B_full", "full block")]; x = np.arange(4)
spanauc = [ref["R1_breath_LR_8s"]["window"]["auc"]] + [R["breath_span_models"][m]["span_auc_test"] for m, _ in spans[1:]]
ax.plot(x, spanauc, "o-", c="C1", label="span-level test AUC (each window/span scored)")
ax.plot(x, [CC["models"][m]["block_auc"] for m, _ in spans], "D-", c="red", label=f"block-level test AUC ({CC['n_blocks']} blocks scored by all four)")
pb = [CC["models"][m]["participant_block_auc_summary"] for m, _ in spans]; ax.errorbar(x, [p["mean"] for p in pb], yerr=[p["sem"] for p in pb], fmt="s-", c="C2", capsize=3, label=f"within-participant block AUC, mean ± SEM (n = {len(CC['participants_used'])})")
ax.plot(x, [R["validation_block_auc"][m] for m, _ in spans], "^--", c="0.5", label="validation block-level AUC (used for model choice)")
ax.axhline(0.5, color="k", ls=":", lw=1); ax.set_xticks(x); ax.set_xticklabels([s for _, s in spans]); ax.set_ylim(0, 1.05); ax.set_xlabel("breathing analysis span"); ax.set_ylabel("ROC-AUC, meditation vs thinking (higher = better; 0.5 = chance)")
ax.set_title("A. Breathing-only classification vs span length", fontsize=10); ax.legend(fontsize=7, loc="lower left")
ax = axs[1]; FE = R["feature_effects"]["full"]; names = sorted(R["feature_names"], key=lambda n: FE["train"][n]["mean"]); yy = np.arange(len(names))
ax.barh(yy - 0.2, [FE["train"][n]["mean"] for n in names], 0.38, xerr=[FE["train"][n]["sem"] for n in names], color="C0", alpha=0.7, capsize=2, label=f"train participants (n = {FE['train'][names[0]]['n']})")
ax.barh(yy + 0.2, [FE["test"][n]["mean"] for n in names], 0.38, xerr=[FE["test"][n]["sem"] for n in names], color="C3", alpha=0.7, capsize=2, label=f"test participants (n = {FE['test'][names[0]]['n']})")
ax.axvline(0, color="k", lw=0.8); ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=8); ax.legend(fontsize=8, loc="lower right")
ax.set_xlabel("Full-block feature: mean(meditation blocks) − mean(thinking blocks)\nwithin participant, training-set SD units (positive = higher in meditation)", fontsize=8.5); ax.set_title("B. Full-block breathing features", fontsize=10)
ax = axs[2]; bl = Z["blocks"]; ts = Z["block_split"] == "test"; mk = {"med1breath": "o", "med2": "s", "think1": "^", "think2": "v"}
for i, s in enumerate(TEST):
    for b in bl[ts & (Z["block_sub"] == s)]:
        v = Z[best_b][bl == b][0]
        if np.isfinite(v): t = b.split("_", 1)[1]; ax.scatter(i + (0.12 if t.startswith("think") else -0.12), v, marker=mk[t], s=50, c=("C1" if t.startswith("med") else "C0"), edgecolor="k", lw=0.5)
ax.axhline(0, color="k", ls=":", lw=1); ax.set_xticks(range(len(TEST))); ax.set_xticklabels([f"{s}\n({'ctrl' if GR[s] == 'control' else 'med'})" for s in TEST], fontsize=7)
ax.set_ylabel(f"{best_b[2:]} breathing-model score (logit; > 0 = predicted meditation)\nstrong regularisation keeps scores near 0; ranking is what AUC uses"); ax.set_title("C. Held-out test blocks (one marker per block)", fontsize=10)
ax.legend(handles=[Line2D([], [], marker=mk[t], ls="", c=("C1" if t.startswith("med") else "C0"), markeredgecolor="k", label=t) for t in mk], fontsize=8, loc="lower right", ncol=2, title="true block type", title_fontsize=8)
fig.tight_layout(); fig.savefig(f"figs/exp23_longer_breath_windows{SUF}.png", dpi=150, bbox_inches="tight")
