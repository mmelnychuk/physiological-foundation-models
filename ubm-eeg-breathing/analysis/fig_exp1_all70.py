"""Figures for Experiment 1 (all 70).  Run from ~/fm-finetune/ubm after eval_exp1_all70.py."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys
R = json.load(open("results/exp1_all70_results.json")); TEST = R["split"]["test"]; grp = R["split"]["group"]
LAB = {"K_constant": "K\nconstant\n(train mean)", "A1_time_ridge": "A1\ntime ridge", "A2_time_ridge_ctx5": "A2\ntime ridge\n±2 patches", "A3_spectral_ridge": "A3\nband-power\nridge",
       "A3c_spectral_ridge_ctx5": "A3c\nband-power\nridge ±2", "B_frozen_ubm_ridge": "B\nfrozen UBM\n+ ridge", "C_lora_ubm": "C\nLoRA UBM"}
M = R["models"]; fig, ax = plt.subplots(figsize=(12.5, 5.5)); x = np.arange(len(M)); rng = np.random.RandomState(0)
for i, m in enumerate(M):
    r = R["results"][m]; nl = r["null"]["ppt_mean_clean"]
    ax.fill_between([i - 0.42, i + 0.42], nl["null_2p5"], nl["null_97p5"], color="0.8", zorder=0, label="95% circular-shift null (1,000 shifts)" if i == 0 else None)
    ax.bar(i, r["per_participant_clean"]["mean"], 0.6, yerr=r["per_participant_clean"]["sem"], color="C3" if m == "C_lora_ubm" else ("C0" if m.startswith("B") else "C7"), alpha=0.75, capsize=4, zorder=2)
    v = np.array([r["per_participant_clean"]["values"][s] for s in TEST]); c = ["C2" if grp[s] == "control" else "k" for s in TEST]
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=14, c=c, zorder=3)
ax.scatter([], [], c="k", s=14, label="test participant (meditator)"); ax.scatter([], [], c="C2", s=14, label="test participant (control)")
ax.axhline(0, color="k", lw=0.6); ax.set_xticks(x); ax.set_xticklabels([LAB[m] + f"\np = {R['results'][m]['null']['ppt_mean_clean']['p_one_sided']:.3f}" for m in M], fontsize=8)
ax.set_ylabel("Mean cosine similarity (higher = better breathing-phase decoding)")
ax.set_title("Experiment 1: breathing-phase decoding from 64-channel EEG, 11 held-out test participants\nbars = mean ± SEM over participants; p (under each label) = one-sided circular-shift p for the participant mean (1,000 shifts)", fontsize=9)
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0); fig.tight_layout(); fig.savefig("figs/exp1_all70_model_comparison.png", dpi=150); plt.close(fig)
if "--comparison-only" in sys.argv: sys.exit(0)
# ---- predictions vs real
Z = np.load("results/exp1_all70_preds.npz")
spec = max(["A3_spectral_ridge", "A3c_spectral_ridge_ctx5"], key=lambda k: R["results"][k]["val_mean_cos"])
pc = R["results"]["C_lora_ubm"]["per_participant_clean"]["values"]; order = sorted(TEST, key=lambda s: pc[s]); pick = [order[-1], order[len(order) // 2]]
sub, task, start, win, clean, sc = Z["sub"], Z["task"], Z["start"], Z["win"], Z["clean"], Z["sc"]
fig, axs = plt.subplots(3, 2, figsize=(14, 8), sharex="col"); info = []
for col, s in enumerate(pick):
    best = None
    for t in sorted(set(task[sub == s])):
        ix = np.where((sub == s) & (task == t))[0]; ix = ix[np.argsort(start[ix])]; run = []
        for j in ix:
            run = run + [j] if clean[j] and (not run or start[j] - start[run[-1]] == 8) else ([j] if clean[j] else [])
            if best is None or len(run) > len(best[1]): best = (t, list(run))
    t, run = best; run = run[:5]; d = np.load(f"prepped_clean/{s}_{t}.npz"); belt = d["resp_patch"][win[run]].reshape(-1); tb = np.arange(len(belt)) / 16
    tp = (np.arange(len(run) * 16) + 0.5) * 0.5; info.append(dict(participant=s, block=t, start_s=float(start[run[0]]), seconds=len(run) * 8, lora_ppt_cos=pc[s]))
    axs[0, col].plot(tb, belt, "k", lw=1); axs[0, col].set_ylabel("belt (z)"); axs[0, col].set_title(f"{s} ({grp[s]}), {t}, {start[run[0]]:.0f}-{start[run[0]] + 8 * len(run):.0f} s; LoRA participant mean cos = {pc[s]:.3f}\n({'highest' if col == 0 else 'median'} LoRA score of 11 test participants)", fontsize=9)
    for r_, k, nm in ((1, 0, "sin φ"), (2, 1, "cos φ")):
        a = axs[r_, col]; a.plot(tp, sc[run][..., k].reshape(-1), "k", lw=1.6, label="real (belt Hilbert phase)")
        a.plot(tp, Z["C_lora_ubm"][run][..., k].reshape(-1), "C3", lw=1.2, label="LoRA UBM (C)"); a.plot(tp, Z[spec][run][..., k].reshape(-1), "C0", lw=1.2, ls="--", label=f"band-power ridge ({spec.split('_')[0]})")
        a.set_ylim(-1.15, 1.15); a.set_ylabel(f"{nm} per 0.5-s patch"); a.axhline(0, color="0.7", lw=0.5)
    axs[2, col].set_xlabel("time within segment (s)")
axs[1, 0].legend(fontsize=8, loc="lower left"); fig.suptitle("Experiment 1: predicted vs real breathing phase on held-out participants (clean contiguous segment; predictions near a flat line = no decoding)", fontsize=10)
fig.tight_layout(); fig.savefig("figs/exp1_all70_pred_vs_real.png", dpi=150); print(json.dumps(info))
