#!/usr/bin/env python3
"""Compare 1000-step LoRA runs (Mac, MPS) with the 400-step box runs, zero-shot and linear ridge on the 8 test people; validation curves."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kluger_common as K, kluger_report as R
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

MAC = os.path.join(R.RES, "mac_1000"); S = K.load_cache(); sp = json.load(open(K.SPLIT_FILE)); zs = R.load_zs()
def mac_test(k): return R.load_ev(os.path.join(MAC, f"test_forecasts_{k}_lr0.0001_seed0_s1000.npz"))
def mac_val(k): return R.load_ev(os.path.join(MAC, "ckpt", f"{k}_lr0.0001_seed0_s1000", "val_forecasts.npz"))
M = {"test": {}, "validation": {}}
base = R.all_models(zs, "test"); basev = R.all_models(zs, "val")
for split, b, mf in (("test", base, mac_test), ("validation", basev, mac_val)):
    M[split] = {"zero-shot, pupil only": b["zero-shot, pupil only"], "zero-shot, + breathing": b["zero-shot, + breathing"],
                "LoRA 400 steps (box CPU), pupil only": b["LoRA, pupil only"], "LoRA 400 steps (box CPU), + breathing": b["LoRA, + breathing"], "LoRA 400 steps (box CPU), + shifted breathing": b["LoRA, + shifted breathing"],
                "LoRA 1000 steps (Mac MPS), pupil only": mf("none"), "LoRA 1000 steps (Mac MPS), + breathing": mf("res"), "LoRA 1000 steps (Mac MPS), + shifted breathing": mf("shuf"),
                "linear ridge, pupil only": b["linear, pupil only"], "linear ridge, + breathing": b["linear, pupil + breathing"]}
PAIRS = [("LoRA 1000 steps (Mac MPS), pupil only", "LoRA 1000 steps (Mac MPS), + breathing"), ("LoRA 1000 steps (Mac MPS), + shifted breathing", "LoRA 1000 steps (Mac MPS), + breathing"),
         ("LoRA 400 steps (box CPU), pupil only", "LoRA 1000 steps (Mac MPS), pupil only"), ("LoRA 400 steps (box CPU), + breathing", "LoRA 1000 steps (Mac MPS), + breathing"),
         ("LoRA 1000 steps (Mac MPS), pupil only", "linear ridge, pupil only"), ("LoRA 1000 steps (Mac MPS), + breathing", "linear ridge, + breathing"),
         ("zero-shot, pupil only", "LoRA 1000 steps (Mac MPS), pupil only"), ("linear ridge, pupil only", "linear ridge, + breathing")]
res = {}
for split in ("validation", "test"):
    r = R.summarise(M[split], S, sp[split]); r["paired"] = [R.paired(r, a, b) for a, b in PAIRS]; res[split] = r
    print(f"\n=== {split}: pooled persistence MAE {r['pooled_persistence']:.4f}, predict-zero MAE {r['pooled_zero_forecast']:.4f}")
    for n, m in r["models"].items(): print(f"  {n:<48} MAE {m['pooled_mae']:.4f}  improvement {m['pooled_improvement_pct']:+.1f}%  better than persistence {m['n_better_than_persistence']}/8")
    for p in r["paired"]: print(f"  paired {p['b']}  minus  {p['a']}: mean MAE diff {p['mean_mae_diff']:+.4f} (negative = second better); second better in {p['n_b_better']}/8; sign-flip p={p['signflip_p']:.3f}")
json.dump(res, open(os.path.join(R.RES, "metrics_mac1000.json"), "w"), indent=1)

r = res["test"]; names = list(r["models"]); cols = {"zero": "tab:blue", "LoRA 400": "tab:orange", "LoRA 1000": "tab:red", "linear": "tab:green"}
fig, ax = plt.subplots(figsize=(18, 8))
for i, n in enumerate(names):
    m = r["models"][n]; v = np.array(m["improvement_pct"]); c = cols["LoRA 1000" if "1000" in n else "LoRA 400" if "400" in n else "linear" if n.startswith("linear") else "zero"]
    ax.bar(i, m["pooled_improvement_pct"], color=c, alpha=0.35 + 0.4 * ("breathing" in n and "shifted" not in n), width=0.7)
    ax.scatter(np.full(len(v), i) + np.linspace(-0.2, 0.2, len(v)), v, color="k", s=14, zorder=3, label="one test participant" if i == 0 else None)
    ax.text(i, -1.2, f"{m['pooled_improvement_pct']:+.1f}%", ha="center", va="top", fontsize=9, fontweight="bold")
pz = (1 - r["pooled_zero_forecast"] / r["pooled_persistence"]) * 100
ax.axhline(0, color="k", lw=1.5); ax.axhline(pz, color="tab:purple", ls="--", label=f"predict zero (person's mean): {pz:+.1f}%"); ax.set_ylim(-6, 72)
ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace(", ", "\n").replace(" (", "\n(").replace("+ shifted breathing", "+ shifted\nbreathing") for n in names], fontsize=8)
ax.set_ylabel("Improvement over persistence (%)\n(reduction in 3 s-ahead pupil MAE; higher = better)", fontsize=10)
ax.set_xlabel("model condition (bar = pooled over all windows of the 8 test participants; dots = individual participants; number = bar value)", fontsize=10)
ax.set_title("Kluger et al. 2024 resting data, 8 held-out test people, 984 overlapping windows; one seed per LoRA run (differences under ~1 percentage point are within noise)", fontsize=10)
ax.legend(loc="upper left", fontsize=9); fig.tight_layout(); fig.savefig(os.path.join(K.HERE, "figs", "kluger_forecast_1000.png"), dpi=140)

fig, axs = plt.subplots(1, 3, figsize=(17, 5))
for ax, (k, lab) in zip(axs, (("none", "pupil only"), ("res", "+ breathing"), ("shuf", "+ shifted breathing"))):
    for f, nm, c in ((os.path.join(R.RES, f"finetune_{k}_lr0.0001_seed0.json"), "400 steps (box CPU)", "tab:orange"), (os.path.join(MAC, f"finetune_{k}_lr0.0001_seed0_s1000.json"), "1000 steps (Mac MPS)", "tab:red")):
        if "s1000" in f:   # the saved JSON log stops at the BEST checkpoint; read the full eval history from the training log instead
            import re
            ev_ = [float(m) for m in re.findall(r"^\{'eval_loss': '([0-9.]+)'", open(os.path.join(MAC, f"mac_ft_{k}_s1000.log")).read(), flags=re.M)]
            L = [(50 * (i + 1), v) for i, v in enumerate(ev_)]
        else:
            L = [(h["step"], h["eval_loss"]) for h in json.load(open(f))["log"] if "eval_loss" in h]
        x, y = zip(*L); ax.plot(x, y, "o-", color=c, label=nm, ms=3)
    ax.set_title(f"LoRA {lab}", fontsize=10); ax.set_xlabel("training step"); ax.set_ylabel("validation loss (Chronos-2 quantile loss; lower = better;\nnot comparable between panels)"); ax.legend(fontsize=8)
fig.suptitle("Validation loss every 50 steps (8 validation people, windows every 6 s); pupil-only 1000-step run early-stopped at step 950 (best step 800); the other two ran all 1000 steps (best step 950)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(K.HERE, "figs", "kluger_val_curves_1000.png"), dpi=130); print("saved figures")
