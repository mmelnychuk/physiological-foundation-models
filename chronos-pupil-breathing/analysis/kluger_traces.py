#!/usr/bin/env python3
"""Actual forecasts vs real pupil for concrete test windows. Window rule (not cherry-picked): for each chosen test person, the window whose
LoRA pupil-only MAE is closest to that person's median window MAE (restricted, for the 'clean' people, to windows with no interpolated
samples in the 10 s of context shown plus the 3 s target)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kluger_common as K, kluger_report as R
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

S = K.load_cache(); sp = json.load(open(K.SPLIT_FILE)); zs = R.load_zs()
ev = {"zero-shot Chronos-2, pupil only": zs["pupil only"], "LoRA, pupil only": R.load_ev(f"{R.RES}/test_forecasts_none_lr0.0001_seed0.npz"),
      "LoRA, + breathing": R.load_ev(f"{R.RES}/test_forecasts_res_lr0.0001_seed0.npz"), "linear ridge, pupil only": R.load_ev(f"{R.RES}/test_forecasts_linear_pupil_only.npz")}
style = {"zero-shot Chronos-2, pupil only": ("tab:blue", "-"), "LoRA, pupil only": ("tab:red", "-"), "LoRA, + breathing": ("tab:orange", "--"), "linear ridge, pupil only": ("tab:green", "-")}
PICK = [("2501", True, "clean recording (5% interpolated)"), ("2140", True, "clean recording (5% interpolated)"),
        ("2521", False, "typical/noisy (34% interpolated)"), ("2214", False, "noisy (47% interpolated)")]
CTX = 160   # 10 s of context shown
fig, axes = plt.subplots(2, 4, figsize=(20, 8), gridspec_kw={"height_ratios": [3, 1]}, sharex="col")
for j, (sid, clean, desc) in enumerate(PICK):
    d = ev["LoRA, pupil only"][sid]; st = d["starts"]; err = np.abs(d["pred"] - d["truth"]).mean(1)
    im = S[sid]["im"].astype(float); c = np.r_[0, np.cumsum(im)]
    ok = ((c[st + K.HORIZON] - c[st - CTX]) == 0) if clean else np.ones(len(st), bool)
    cand = np.flatnonzero(ok); k = cand[np.argmin(np.abs(err[cand] - np.median(err[ok])))]; s0 = st[k]
    t = (np.arange(-CTX, K.HORIZON)) / K.FS; ax, ar = axes[0, j], axes[1, j]
    p = S[sid]["p"]; ax.plot(t[:CTX], p[s0 - CTX:s0], "k", lw=1.6, label="real pupil (context)"); ax.plot(t[CTX:], p[s0:s0 + K.HORIZON], "k", lw=3, label="real pupil (to be forecast)")
    for n, e in ev.items():
        kk = list(e[sid]["starts"]).index(s0); col, ls = style[n]
        ax.plot(t[CTX:], e[sid]["pred"][kk], color=col, ls=ls, lw=2, label=f"{n} (MAE {np.abs(e[sid]['pred'][kk]-e[sid]['truth'][kk]).mean():.2f})")
    imm = S[sid]["im"][s0 - CTX:s0 + K.HORIZON]
    ax.fill_between(t, 0, 1, where=imm, transform=ax.get_xaxis_transform(), color="grey", alpha=0.25, label="interpolated by authors" if imm.any() else None)
    ax.text(0.01, 0.01, "3 s MAE (z, lower = better):\n" + "\n".join(f"{n.split(',')[0] if False else n}: {np.abs(e[sid]['pred'][list(e[sid]['starts']).index(s0)] - e[sid]['truth'][list(e[sid]['starts']).index(s0)]).mean():.2f}" for n, e in ev.items()), transform=ax.transAxes, fontsize=7, va="bottom", ha="left", bbox=dict(fc="white", ec="grey", alpha=0.85))
    ax.axvline(0, color="grey", ls=":"); ax.set_title(f"participant {sid}: {desc}\nwindow starting {s0/K.FS+K.TRIM_S:.0f} s into recording", fontsize=10)
    ar.plot(t, S[sid]["r"][s0 - CTX:s0 + K.HORIZON], color="tab:purple", lw=1.5); ar.axvline(0, color="grey", ls=":")
    ar.set_xlabel("time relative to forecast start (s)")
    if j == 0:
        ax.set_ylabel("pupil size, 0.1-1 Hz band-passed,\nz-score (unitless)"); ar.set_ylabel("breathing belt, 0.1-1 Hz\nband-passed, z-score\n(belt polarity not verified)")
fig.suptitle("Forecast 3 s of pupil from 32 s of context (last 10 s shown): real signal vs model predictions, 4 held-out test windows (window = person's median-error window, not hand-picked)", fontsize=11)
h, l = axes[0, 0].get_legend_handles_labels(); h2, l2 = axes[0, 3].get_legend_handles_labels()
for hh, ll in zip(h2, l2):
    if ll.startswith("interpolated"): h.append(hh); l.append(ll)
fig.legend(h, [x.split(" (MAE")[0] for x in l], loc="lower center", ncol=7, fontsize=9, title="Thick black = real pupil to be forecast; coloured lines = 3 s forecasts (median). Per-window 3 s MAE in each panel (z-score units, lower = better).", title_fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(K.HERE, "figs", "kluger_forecast_traces.png"), dpi=120); print("saved")
