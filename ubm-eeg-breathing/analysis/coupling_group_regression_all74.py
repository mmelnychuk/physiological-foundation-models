"""Meditators vs controls and years-of-practice regressions on per-participant sinusoidal coupling (z_i and A_i) from results/fz_rois_128hz_01s_all74_<roi>.json.
Run from ~/fm-finetune/ubm.  All p values are UNCORRECTED; BH-FDR q values are given within each (test type, outcome, block set) family for transparency (indices and ROIs are strongly correlated)."""
import json, csv, os, numpy as np
from scipy import stats
ROIS = ["global64", "fz", "fz_cluster", "acc_midline"]; METRICS = ["delta", "theta", "alpha", "beta", "gamma", "theta_beta", "alpha_delta"]; SETS = ["all_blocks", "meditation_blocks", "thinking_blocks"]
PT = {r["participant_id"]: r for r in csv.DictReader(open("splits/participants_ds003969.tsv"), delimiter="\t")}
def yop(s):
    v = PT[s]["years_of_practice"]
    try: return float(v)
    except ValueError: return None
grp = lambda s: "controls" if PT[s]["group"] == "ctr" else "meditators"
rng = np.random.default_rng(20261214); NPERM = 10000
def perm_test(a, b):
    a = np.asarray(a); b = np.asarray(b); obs = a.mean() - b.mean(); pool = np.r_[a, b]; na = len(a); cnt = 0
    idx = np.array([rng.permutation(len(pool)) for _ in range(NPERM)]); d = pool[idx[:, :na]].mean(1) - pool[idx[:, na:]].mean(1)
    return float(obs), float((1 + (np.abs(d) >= abs(obs)).sum()) / (1 + NPERM))
def ols_sp(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 4 or np.ptp(x) == 0: return None
    lr = stats.linregress(x, y); sp = stats.spearmanr(x, y)
    return dict(n=int(len(x)), slope=float(lr.slope), intercept=float(lr.intercept), r=float(lr.rvalue), R2=float(lr.rvalue ** 2), p_ols=float(lr.pvalue), rho=float(sp.statistic), p_spearman=float(sp.pvalue))
res = dict(note=__doc__, n_perm_label_shuffle=NPERM, rois=ROIS, metrics=METRICS, sets=SETS, comparison={}, regression={}, participants_table={})
for s, r in PT.items(): res["participants_table"][s] = dict(group=r["group"], class_=grp(s), years_of_practice=r["years_of_practice"], age=r["age"], gender=r["gender"])
DATA = {}
for roi in ROIS:
    f = f"results/fz_rois_128hz_01s_all74_{roi}.json"
    if not os.path.exists(f): continue
    J = json.load(open(f)); L = J["results"]["paper_128Hz_0.1s_10bins_log"]
    for st in SETS:
        for m in METRICS:
            r = L.get(st, {}).get(m)
            if r and r.get("sinusoid"):
                DATA[(roi, st, m)] = dict(names=r["participants"], A=r["sinusoid"]["A_per_participant"], z=r["sinusoid"]["z_A_per_participant"], sec=r["clean_seconds_per_participant"])
for (roi, st, m), d in DATA.items():
    key = f"{roi}|{st}|{m}"; names = d["names"]
    for outc in ("z", "A"):
        v = d[outc]; ctr = [v[s] for s in names if grp(s) == "controls"]; med = [v[s] for s in names if grp(s) == "meditators"]
        if len(ctr) >= 3 and len(med) >= 3:
            U = stats.mannwhitneyu(med, ctr, alternative="two-sided"); diff, pp = perm_test(med, ctr)
            res["comparison"].setdefault(key, {})[outc] = dict(n_meditators=len(med), n_controls=len(ctr), median_meditators=float(np.median(med)), median_controls=float(np.median(ctr)), mean_meditators=float(np.mean(med)), mean_controls=float(np.mean(ctr)),
                U=float(U.statistic), p_mannwhitney=float(U.pvalue), mean_diff_med_minus_ctr=diff, p_perm_two_sample=pp, rank_biserial=float(2 * U.statistic / (len(med) * len(ctr)) - 1))
        both = [s for s in names if yop(s) is not None]; medo = [s for s in both if grp(s) == "meditators"]
        res["regression"].setdefault(key, {})[outc] = dict(
            all_valid_with_controls_as_0=ols_sp([yop(s) for s in both], [v[s] for s in both]), meditators_only=ols_sp([yop(s) for s in medo], [v[s] for s in medo]),
            n_excluded_missing_yop=int(sum(yop(s) is None for s in names)), excluded_missing_yop=[s for s in names if yop(s) is None])
    sec = [d["sec"][s] for s in names]; res["regression"][key]["diagnostic_spearman_A_vs_clean_seconds"] = dict(rho=float(stats.spearmanr(sec, [d["A"][s] for s in names]).statistic), p=float(stats.spearmanr(sec, [d["A"][s] for s in names]).pvalue))
# BH-FDR within families
def bh(items):  # items: list of (key, p)
    items = sorted(items, key=lambda t: t[1]); n = len(items); q = {}; prev = 1.0
    for i in range(n - 1, -1, -1):
        prev = min(prev, items[i][1] * n / (i + 1)); q[items[i][0]] = prev
    return q
fams = {}
for key, v in res["comparison"].items():
    roi, st, m = key.split("|")
    for outc, r in v.items():
        fams.setdefault(("mwu", outc, st), []).append((key, r["p_mannwhitney"])); fams.setdefault(("perm", outc, st), []).append((key, r["p_perm_two_sample"]))
for key, v in res["regression"].items():
    roi, st, m = key.split("|")
    for outc in ("z", "A"):
        for sub in ("all_valid_with_controls_as_0", "meditators_only"):
            r = v[outc][sub]
            if r: fams.setdefault(("ols", outc, sub, st), []).append((key, r["p_ols"])); fams.setdefault(("spearman", outc, sub, st), []).append((key, r["p_spearman"]))
for fam, items in fams.items():
    q = bh(items)
    for key, _ in items:
        roi, st, m = key.split("|")
        if fam[0] in ("mwu", "perm"): res["comparison"][key][fam[1]]["q_bh_" + fam[0]] = q[key]
        else: res["regression"][key][fam[1]][fam[2]]["q_bh_" + fam[0]] = q[key]
res["n_tests_per_family"] = {"|".join(k): len(v) for k, v in fams.items()}
json.dump(res, open("results/coupling_group_regression_all74.json", "w"), indent=1)
# ---------------- figures ----------------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160})
LAB = {"delta": "Delta\n1–3 Hz", "theta": "Theta\n3–7 Hz", "alpha": "Alpha\n8–13 Hz", "beta": "Beta\n13–30 Hz", "gamma": "Gamma\n30–40 Hz", "theta_beta": "Theta/\nBeta", "alpha_delta": "Alpha/\nDelta"}
RN = {"global64": "Global (all 64 channels averaged)", "fz": "Fz", "fz_cluster": "Fz cluster (Fz, F1, F2, AFz, FCz)", "acc_midline": "Frontocentral midline (FCz, FC1, FC2, Cz)"}
CM, CC = "#d95f02", "#4a6fa5"
have = [r for r in ROIS if (r, "all_blocks", "theta") in DATA]
os.makedirs("figs", exist_ok=True)
fig, axes = plt.subplots(2, len(have), figsize=(6.2 * len(have), 8.6), squeeze=False)
for ci, roi in enumerate(have):
    for ri, (outc, yl) in enumerate([("z", "z_i = (A_i − null mean) / null SD\n(higher = stronger respiratory sinusoid\nthan chance for that person)"), ("A", "A_i, sinusoid amplitude (log-power units,\nzero-to-peak; higher = stronger coupling)")]):
        ax = axes[ri, ci]
        for mi, m in enumerate(METRICS):
            d = DATA.get((roi, "all_blocks", m))
            if not d: continue
            for off, g, col in [(-0.19, "controls", CC), (0.19, "meditators", CM)]:
                v = np.array([d[outc][s] for s in d["names"] if grp(s) == g]); x = mi + off
                ax.boxplot([v], positions=[x], widths=0.3, showfliers=False, patch_artist=True, boxprops=dict(facecolor=col, alpha=0.35, edgecolor=col), medianprops=dict(color="k"), whiskerprops=dict(color=col), capprops=dict(color=col))
                ax.scatter(x + (np.random.default_rng(mi).random(len(v)) - 0.5) * 0.18, v, s=7, color=col, alpha=0.7, zorder=3)
            c = res["comparison"].get(f"{roi}|all_blocks|{m}", {}).get(outc)
            if c and c["p_mannwhitney"] < 0.05: ax.text(mi, ax.get_ylim()[1], "*", ha="center", va="top", fontsize=14, color="k")
        ax.set_xticks(range(len(METRICS))); ax.set_xticklabels([LAB[m] for m in METRICS], fontsize=8.5); ax.set_ylabel(yl, fontsize=9)
        if ri == 0: ax.set_title(RN[roi], fontsize=11)
        if outc == "z": ax.axhline(0, color="0.6", lw=0.7)
n_c = sum(1 for s in PT if grp(s) == "controls" and s in DATA[(have[0], "all_blocks", "theta")]["names"]); n_m = len(DATA[(have[0], "all_blocks", "theta")]["names"]) - n_c
fig.suptitle(f"Respiratory-phase coupling strength: meditators (n = {n_m}, orange) vs controls (n = {n_c}, blue); all blocks, 128 Hz, 0.1-s step\nBoxes: median/IQR; dots: participants; * = Mann-Whitney p < 0.05, UNCORRECTED (7 indices × 4 ROIs × 2 outcomes tested)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("figs/meditators_vs_controls_coupling_all74.png", bbox_inches="tight"); plt.close(fig)
rows = [r for r in ["global64", "fz"] if r in have]
fig, axes = plt.subplots(len(rows), 7, figsize=(26, 4.6 * len(rows)), squeeze=False)
for ri, roi in enumerate(rows):
    for mi, m in enumerate(METRICS):
        ax = axes[ri, mi]; d = DATA[(roi, "all_blocks", m)]; ns = [s for s in d["names"] if yop(s) is not None]
        x = np.array([yop(s) for s in ns]); y = np.array([d["z"][s] for s in ns]); isc = np.array([grp(s) == "controls" for s in ns])
        ax.scatter(x[isc], y[isc], s=18, color=CC, label="controls (coded 0 yr)", alpha=0.8); ax.scatter(x[~isc], y[~isc], s=22, color=CM, label="meditators", alpha=0.85)
        rm = res["regression"][f"{roi}|all_blocks|{m}"]["z"]
        if rm["meditators_only"]:
            r_ = rm["meditators_only"]; xx = np.linspace(0, x.max(), 20); ax.plot(xx, r_["intercept"] + r_["slope"] * xx, color=CM, lw=1.8, label="OLS, meditators only")
        if rm["all_valid_with_controls_as_0"]:
            r_ = rm["all_valid_with_controls_as_0"]; xx = np.linspace(0, x.max(), 20); ax.plot(xx, r_["intercept"] + r_["slope"] * xx, color="k", lw=1.2, ls="--", label="OLS, all (controls = 0)")
        a, b = rm["all_valid_with_controls_as_0"], rm["meditators_only"]
        ax.set_title(f"{LAB[m].replace(chr(10), ' ')}\nAll n={a['n']}: r={a['r']:+.2f}, p={a['p_ols']:.3f}; ρ={a['rho']:+.2f}, p={a['p_spearman']:.3f}\nMeditators n={b['n']}: r={b['r']:+.2f}, p={b['p_ols']:.3f}; ρ={b['rho']:+.2f}, p={b['p_spearman']:.3f}", fontsize=8.5)
        ax.set_xlabel("Years of meditation practice"); 
        if mi == 0: ax.set_ylabel(f"{RN[roi].split(' (')[0]}\nz_i (higher = stronger coupling)")
        ax.axhline(0, color="0.7", lw=0.6)
        if ri == 0 and mi == 0: ax.legend(fontsize=7.5, loc="upper right")
fig.suptitle("Years of practice vs respiratory-phase coupling strength (z_i), all blocks, 128 Hz / 0.1-s step; r, p = OLS; ρ = Spearman; p values UNCORRECTED", fontsize=12.5)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("figs/years_practice_vs_coupling_all74.png", bbox_inches="tight"); plt.close(fig)
print("done", len(DATA), "analysis cells")
