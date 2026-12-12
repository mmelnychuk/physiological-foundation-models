#!/usr/bin/env python3
"""Metrics, paired statistics and chart for the Kluger/Chronos-2 forecasting experiment.
usage: python analysis/kluger_report.py [--lora-none TAG --lora-res TAG [--lora-shuf TAG]]  (TAG like none_lr0.0001_seed0)"""
import argparse, itertools, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kluger_common as K

RES = os.path.join(K.HERE, "results")


def load_ev(path):
    z = np.load(path); ev = {}
    for k in z.files:
        sid, f = k.split("|")
        ev.setdefault(sid, {})[f] = z[k]
    return ev


def load_zs():
    z = np.load(os.path.join(RES, "zeroshot_forecasts.npz")); out = {}
    for k in z.files:
        n, sid, f = k.split("|"); out.setdefault(n, {}).setdefault(sid, {})[f] = z[k]
    return out


def clean_mask(S, sid, starts):
    """True when no interpolated sample lies in the 3 s target and at most 10% of the 32 s context is interpolated."""
    im = S[sid]["im"].astype(float); c = np.r_[0, np.cumsum(im)]
    ctx = (c[starts] - c[starts - K.CONTEXT]) / K.CONTEXT
    tgt = c[starts + K.HORIZON] - c[starts]
    return (tgt == 0) & (ctx <= 0.10)


def per_participant(ev, S, clean_only=False):
    rows = {}
    for sid, d in ev.items():
        m = clean_mask(S, sid, d["starts"]) if clean_only else np.ones(len(d["starts"]), bool)
        if m.sum() == 0: continue
        t = d["truth"][m]
        rows[sid] = dict(n=int(m.sum()), pers=np.abs(t - d["last"][m, None]).mean(), zero=np.abs(t).mean(),
                         **({"model": np.abs(t - d["pred"][m]).mean()} if "pred" in d else {}))
    return rows


def signflip_p(diff):
    """Exact two-sided sign-flip permutation p for mean(diff) = 0 (n <= 20)."""
    diff = np.asarray(diff); n = len(diff); obs = abs(diff.mean())
    cnt = sum(abs((np.array(s) * diff).mean()) >= obs - 1e-12 for s in itertools.product([-1, 1], repeat=n))
    return cnt / 2 ** n


def summarise(models, S, ids, clean_only=False):
    """models: name -> ev. Returns per-participant MAE table and improvements vs persistence."""
    P = {n: per_participant({s: e[s] for s in ids}, S, clean_only) for n, e in models.items()}
    first = next(iter(P.values())); ids = [s for s in ids if s in first]
    pers = np.array([first[s]["pers"] for s in ids]); zero = np.array([first[s]["zero"] for s in ids]); nw = np.array([first[s]["n"] for s in ids])
    out = dict(ids=ids, n_windows=nw.tolist(), persistence=pers.tolist(), zero_forecast=zero.tolist(), models={})
    out["pooled_persistence"] = float((pers * nw).sum() / nw.sum()); out["pooled_zero_forecast"] = float((zero * nw).sum() / nw.sum())
    out["zero_forecast_improvement_pct_per_participant"] = ((1 - zero / pers) * 100).tolist()
    for n, P_n in P.items():
        m = np.array([P_n[s]["model"] for s in ids]); imp = (1 - m / pers) * 100
        out["models"][n] = dict(mae=m.tolist(), improvement_pct=imp.tolist(), pooled_mae=float((m * nw).sum() / nw.sum()),
                                pooled_improvement_pct=float((1 - (m * nw).sum() / (pers * nw).sum()) * 100),
                                mean_participant_improvement_pct=float(imp.mean()), n_better_than_persistence=int((m < pers).sum()))
    return out


def paired(out, a, b):
    """b minus a in MAE (negative = b better), per participant."""
    d = np.array(out["models"][b]["mae"]) - np.array(out["models"][a]["mae"])
    return dict(a=a, b=b, mean_mae_diff=float(d.mean()), n_b_better=int((d < 0).sum()), n=len(d), signflip_p=signflip_p(d))


LORA = {"LoRA, pupil only": "none_lr0.0001_seed0", "LoRA, + breathing": "res_lr0.0001_seed0", "LoRA, + shifted breathing": "shuf_lr0.0001_seed0"}
LIN = {"linear, pupil only": "pupil_only", "linear, breathing only": "breathing_only", "linear, pupil + breathing": "pupil_breathing",
       "linear, pupil + shifted breathing": "pupil_shifted_breathing"}
PAIRS = (("zero-shot, pupil only", "zero-shot, + breathing"), ("zero-shot, + shifted breathing", "zero-shot, + breathing"),
         ("LoRA, pupil only", "LoRA, + breathing"), ("LoRA, + shifted breathing", "LoRA, + breathing"),
         ("zero-shot, pupil only", "LoRA, pupil only"), ("zero-shot, + breathing", "LoRA, + breathing"),
         ("linear, pupil only", "linear, breathing only"), ("linear, pupil only", "linear, pupil + breathing"),
         ("linear, pupil + shifted breathing", "linear, pupil + breathing"),
         ("LoRA, pupil only", "linear, pupil only"), ("LoRA, + breathing", "linear, pupil + breathing"))


def all_models(zs, split):
    m = {"zero-shot, pupil only": zs["pupil only"], "zero-shot, + breathing": zs["+ breathing"], "zero-shot, + shifted breathing": zs["+ shifted breathing"]}
    for lab, tag in LORA.items():
        f = os.path.join(RES, f"test_forecasts_{tag}.npz") if split == "test" else os.path.join(RES, "ckpt", tag, "val_forecasts.npz")
        if os.path.exists(f): m[lab] = load_ev(f)
    for lab, tag in LIN.items():
        f = os.path.join(RES, f"{'test' if split == 'test' else 'val'}_forecasts_linear_{tag}.npz")
        if os.path.exists(f): m[lab] = load_ev(f)
    return m


def main():
    S = K.load_cache(); sp = json.load(open(K.SPLIT_FILE)); zs = load_zs()
    M = {"validation": all_models(zs, "val"), "test": all_models(zs, "test")}
    M["validation"] = {k: v for k, v in M["validation"].items()}
    result = {}
    for setname in ("validation", "test"):
        ids = sp[setname]
        for co in (False, True):
            key = setname + (" [clean windows only]" if co else "")
            r = summarise(M[setname], S, ids, co); result[key] = r
            r["paired"] = [paired(r, x, y) for x, y in PAIRS if x in r["models"] and y in r["models"]]
    ids16 = sp["validation"] + sp["test"]; zs_only = {k: v for k, v in M["test"].items() if k.startswith("zero")}
    for co in (False, True):
        key = "zero-shot only, validation+test (16 people)" + (" [clean windows only]" if co else "")
        r = summarise(zs_only, S, ids16, co); result[key] = r
        r["paired"] = [paired(r, x, y) for x, y in PAIRS[:2] if x in r["models"] and y in r["models"]]
    use = {}
    for ids_name in ("validation", "test"):
        ids = sp[ids_name]
        use[ids_name] = dict(zs_pupilonly_vs_breathing=float(np.mean([np.abs(zs["+ breathing"][s]["pred"] - zs["pupil only"][s]["pred"]).mean() for s in ids])),
                             zs_breathing_vs_shifted=float(np.mean([np.abs(zs["+ breathing"][s]["pred"] - zs["+ shifted breathing"][s]["pred"]).mean() for s in ids])))
    result["covariate_usage_mean_abs_forecast_difference"] = use
    lj = os.path.join(RES, "linear_ridge.json")
    if os.path.exists(lj): result["linear_ridge_settings"] = json.load(open(lj))
    json.dump(result, open(os.path.join(RES, "metrics.json"), "w"), indent=1)
    for k, r in result.items():
        if k.startswith("covariate") or k.startswith("linear_ridge"): continue
        print(f"\n=== {k}: {len(r['ids'])} participants, {sum(r['n_windows'])} windows; pooled persistence MAE {r['pooled_persistence']:.4f}, zero-forecast MAE {r['pooled_zero_forecast']:.4f}")
        for n, m in r["models"].items():
            print(f"  {n:<36} pooled MAE {m['pooled_mae']:.4f}  pooled improvement {m['pooled_improvement_pct']:+.1f}%  mean per-person {m['mean_participant_improvement_pct']:+.1f}%  better than persistence in {m['n_better_than_persistence']}/{len(r['ids'])}")
        for p in r["paired"]:
            print(f"  paired: {p['b']} vs {p['a']}: mean MAE diff {p['mean_mae_diff']:+.4f} (negative = second better); second better in {p['n_b_better']}/{p['n']}; sign-flip p={p['signflip_p']:.3f}")
    chart(result)


def chart(result):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    r = result["test"]; names = list(r["models"])
    cols = {"zero-shot": "tab:blue", "LoRA": "tab:red", "linear": "tab:green"}
    fig, ax = plt.subplots(figsize=(15, 7.5))
    for i, n in enumerate(names):
        m = r["models"][n]; v = np.array(m["improvement_pct"])
        ax.bar(i, m["pooled_improvement_pct"], color=cols[n.split(",")[0]], alpha=0.3 + 0.35 * ("+ breathing" in n or "pupil + breathing" in n), width=0.7)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.2, 0.2, len(v)), v, color="k", s=14, zorder=3, label="one test participant" if i == 0 else None)
        ax.text(i, max(m["pooled_improvement_pct"], 0) + 0.8 if False else -1.2, f"{m['pooled_improvement_pct']:+.1f}%", ha="center", va="top", fontsize=9, fontweight="bold")
    pz = (1 - r["pooled_zero_forecast"] / r["pooled_persistence"]) * 100
    ax.axhline(0, color="k", lw=1.5)
    ax.axhline(pz, color="tab:purple", ls="--", lw=1.2, label=f"predict zero (the person's mean): {pz:+.1f}%")
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace(", ", "\n").replace(" + ", " +\n").replace("shifted breathing", "shifted\nbreathing") for n in names], fontsize=8)
    ax.set_ylim(-6, 72)
    ax.set_ylabel("Improvement over persistence (%)\n(reduction in 3 s-ahead pupil MAE; higher = better)", fontsize=10)
    ax.text(len(names) - 0.55, 1.0, "0 = same error as persistence (last value)", ha="right", va="bottom", fontsize=8)
    ax.set_xlabel("model condition (bar = pooled over all windows of the 8 test participants; dots = individual participants; number = bar value)", fontsize=10)
    ax.set_title("Kluger et al. 2024 resting data, 8 held-out test participants, 984 overlapping windows (small n: treat differences below ~1 percentage point as noise)", fontsize=10)
    ax.legend(loc="upper left", fontsize=9); fig.tight_layout()
    fig.savefig(os.path.join(K.HERE, "figs", "kluger_forecast_improvement.png"), dpi=140)
    print("saved figs/kluger_forecast_improvement.png")


if __name__ == "__main__":
    main()
