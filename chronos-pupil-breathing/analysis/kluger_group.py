#!/usr/bin/env python3
"""Pupil-breathing coupling in Kluger, Gross & Keitel 2024 (J Neurosci) resting-state data (OSF ysb3g, preproc_rest.zip).
Methods: Welch 60 s Hann, 50% overlap at 16 Hz, coherence at each person's own
breathing-peak bin vs 500 circular-shift surrogates, pupil power at breathing frequency vs local background, aligned group spectrum.
Pupil used: channel 'eyepupil_int' (the authors' blink/outlier-interpolated pupil; NOT band-passed, slow drift kept).
Respiration: channel 'respir' (authors already applied zero-phase 0.01-10 Hz Butterworth, so no further filtering here)."""
import glob, os, sys, json
import numpy as np
import scipy.io as sio
from scipy import signal
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "analysis"))
FS_IN, FS = 600, 16
rng = np.random.default_rng(0)


def load(path):
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["data"]
    lab = list(d.label); T = np.asarray(d.trial)
    g = lambda n: T[lab.index(n)].astype(float)
    art = np.atleast_2d(np.asarray(d.cfg.artfctdef.blink.artifact, float))
    return dict(raw=g("eyepupil"), pint=g("eyepupil_int"), res=g("respir"), art=art if art.size else np.zeros((0, 2)), n=T.shape[1], fs=d.fsample)


def to16(x):
    return signal.resample_poly(x, 4, 150)


def welch16(x):
    return signal.welch(x, fs=FS, window="hann", nperseg=60 * FS, noverlap=30 * FS, detrend="constant")


def coh_at(a, b, ib):
    _, C = signal.coherence(a, b, fs=FS, window="hann", nperseg=60 * FS, noverlap=30 * FS, detrend="constant")
    return C[ib]


def main():
    files = sorted(glob.glob(os.path.join(HERE, "data/kluger/preproc/A*.mat")))
    D = []
    for fpath in files:
        s = os.path.basename(fpath)[1:5]
        r = load(fpath); n = r["n"]
        interp = np.zeros(n, bool); interp = (r["pint"] != r["raw"])
        winflag = np.zeros(n, bool)
        for a, b in r["art"]:
            if np.isfinite(a) and np.isfinite(b): winflag[max(int(a), 0):min(int(b) + 1, n)] = True
        nanraw = ~np.isfinite(r["raw"]); zero = r["raw"] <= 0
        d = dict(sub=s, n=n, fs=r["fs"], pct_interp=100 * interp.mean(), pct_blinkwin=100 * winflag.mean(), nblink=len(r["art"]),
                 n_nonfinite_raw=int(nanraw.sum()), n_le0_raw=int(zero.sum()), pint_nan=int((~np.isfinite(r["pint"])).sum()),
                 raw_min=np.nanmin(r["raw"]), raw_max=np.nanmax(r["raw"]), raw_median=np.nanmedian(r["raw"]))
        # longest interpolated gap
        e = np.diff(np.r_[0, interp, 0]); st, en = np.flatnonzero(e == 1), np.flatnonzero(e == -1)
        d["longest_gap_s"] = (en - st).max() / r["fs"] if len(st) else 0
        p16, r16 = to16(r["pint"]), to16(r["res"]); d["p16"], d["r16"] = p16, r16
        d["raw16"] = to16(r["raw"])
        f, d["Pp"] = welch16(p16); _, d["Pr"] = welch16(r16); d["f"] = f
        rp = signal.sosfiltfilt(signal.butter(2, [0.05, 1.0], btype="bandpass", fs=r["fs"], output="sos"), r["res"])
        pk, _ = signal.find_peaks(rp, distance=int(1.2 * r["fs"]), prominence=0.3 * rp.std())
        d["n_breaths"] = len(pk); d["f_det"] = 1 / np.median(np.diff(pk) / r["fs"]) if len(pk) > 3 else np.nan
        d["ibi_sd"] = np.std(np.diff(pk) / r["fs"]) if len(pk) > 3 else np.nan
        if not np.isfinite(d["f_det"]): d["f_det"] = f[(f > 0.1) & (f < 0.6)][np.argmax(d["Pr"][(f > 0.1) & (f < 0.6)])]
        rb = (f >= 0.7 * d["f_det"]) & (f <= 1.3 * d["f_det"]); ib = np.where(rb)[0][np.argmax(d["Pr"][rb])]
        d["ib"] = ib; d["f_resp"] = f[ib]; d["rate"] = 60 * f[ib]
        fr = f[ib]
        bg = (np.abs(f - 0.775 * fr) <= 0.075 * fr) | (np.abs(f - 1.225 * fr) <= 0.075 * fr)
        d["ratio"] = d["Pp"][ib] / np.exp(np.mean(np.log(d["Pp"][bg])))
        d["coh"] = coh_at(p16, r16, ib)
        sur = []
        for _ in range(500):
            sh = rng.integers(15 * FS, len(r16) - 15 * FS); sur.append(coh_at(p16, np.roll(r16, sh), ib))
        d["sur"] = np.array(sur); d["thr"] = np.percentile(sur, 95)
        D.append(d)
        print(f"{s}: {n/r['fs']:.0f}s fs={r['fs']} interp {d['pct_interp']:.1f}% (blink windows {d['pct_blinkwin']:.1f}%, {d['nblink']} blinks) f_resp {fr:.3f} ({d['rate']:.1f}/min, {d['n_breaths']} breaths) "
              f"ratio {d['ratio']:.2f} coh {d['coh']:.3f} thr {d['thr']:.3f}", flush=True)
    nseg = 1 + (D[0]["p16"].size - 60 * FS) // (30 * FS)
    print(f"\nN = {len(D)}; Welch segments per person: {nseg}; df {D[0]['f'][1]-D[0]['f'][0]:.4f} Hz")
    lens = sorted(set((d["n"], d["fs"]) for d in D)); print("distinct (samples, fs):", lens)
    pi = np.array([d["pct_interp"] for d in D]); print(f"interpolated %: median {np.median(pi):.1f}, mean {pi.mean():.1f}, min {pi.min():.1f}, max {pi.max():.1f}; people >20%: {sum(pi>20)}, >40%: {sum(pi>40)}")
    above = [d["sub"] for d in D if d["coh"] > d["thr"]]
    print(f"people above own 95% surrogate threshold: {len(above)} of {len(D)} (chance ~{0.05*len(D):.1f}): {above}")
    sur = np.mean([d["sur"] for d in D], axis=0); obs = np.mean([d["coh"] for d in D])
    print(f"group mean coherence {obs:.3f}; shuffled mean {sur.mean():.3f}, 95th pct {np.percentile(sur,95):.3f}, p={np.mean(sur>=obs):.4f}")
    ratios = np.array([d["ratio"] for d in D]); print(f"pupil/background ratio at breathing frequency: mean {ratios.mean():.2f}, median {np.median(ratios):.2f}; >1.5: {sum(ratios>1.5)}; <1: {sum(ratios<1)}")
    good = [d for d in D if d["pct_interp"] < 20]
    sg = np.mean([d["sur"] for d in good], axis=0); og = np.mean([d["coh"] for d in good])
    print(f"SENSITIVITY (people with <20% interpolated, n={len(good)}): group mean coherence {og:.3f} vs shuffled 95th pct {np.percentile(sg,95):.3f}, p={np.mean(sg>=og):.4f}; above own threshold {sum(d['coh']>d['thr'] for d in good)}")
    # sign / lead-lag of the coupling at breathing frequency (phase of cross spectrum), descriptive
    ph = []
    for d in D:
        fcs, Pxy = signal.csd(d["r16"], d["p16"], fs=FS, window="hann", nperseg=60 * FS, noverlap=30 * FS)
        ph.append(np.angle(Pxy[d["ib"]]))
    ph = np.array(ph); R = np.abs(np.mean(np.exp(1j * ph)))
    print(f"cross-spectrum phase (breathing -> pupil) at breathing frequency: circular mean {np.degrees(np.angle(np.mean(np.exp(1j*ph)))):.0f} deg, resultant length {R:.2f} (Rayleigh p ~ {np.exp(-len(ph)*R**2):.3f})")

    # aligned spectrum
    x = np.geomspace(0.25, 4, 120); A_ = {}
    for key in ("Pp", "Pr"):
        rows = []
        for d in D:
            fx = d["f"] / d["f_resp"]; P = d[key]
            ref_m = ((fx >= 0.5) & (fx <= 2)) & (np.abs(fx - 1) > 0.15); ref = np.exp(np.mean(np.log(P[ref_m])))
            rows.append(np.interp(np.log(x), np.log(fx[1:]), np.log(P[1:] / ref)))
        A_[key] = np.array(rows)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    order = np.argsort([-d["coh"] for d in D]); Ds = [D[i] for i in order]
    fig = plt.figure(figsize=(14, 12)); gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.2], height_ratios=[1.3, 1])
    a1 = fig.add_subplot(gs[:, 0]); a2 = fig.add_subplot(gs[0, 1]); a3 = fig.add_subplot(gs[1, 1])
    yy = np.arange(len(Ds))[::-1]
    for y, d in zip(yy, Ds):
        a1.plot([0, d["thr"]], [y, y], color="tab:blue", alpha=.25, lw=5, solid_capstyle="butt")
        a1.plot(d["coh"], y, "o", ms=4, color="tab:red" if d["coh"] > d["thr"] else "tab:blue")
    a1.set_yticks(yy); a1.set_yticklabels([f"{d['sub']} ({d['rate']:.0f}/min, {d['pct_interp']:.0f}% interp.)" for d in Ds], fontsize=6)
    a1.set_ylim(-1, len(Ds)); a1.set_xlim(0, max(0.7, max(d["coh"] for d in D) * 1.1))
    a1.plot([], [], "o", color="tab:blue", label="coherence, below own threshold"); a1.plot([], [], "o", color="tab:red", label="coherence, above own threshold")
    a1.plot([], [], lw=5, color="tab:blue", alpha=.25, label="bar = this person's shuffled-breathing 95th percentile")
    a1.set_xlabel("magnitude-squared coherence at the person's own breathing-peak bin (0-1)")
    a1.set_title(f"A. Coherence at each person's breathing frequency (n = {len(D)}, sorted)", fontsize=10); a1.legend(loc="lower right", fontsize=7); a1.grid(axis="x", alpha=.3)
    g = A_["Pp"]; a2.plot(x, np.exp(g.mean(0)), color="tab:blue", lw=2, label="pupil (authors' interpolated pupil)")
    se = g.std(0, ddof=1) / np.sqrt(len(g)); a2.fill_between(x, np.exp(g.mean(0) - 2 * se), np.exp(g.mean(0) + 2 * se), color="tab:blue", alpha=.18)
    gr = np.exp(A_["Pr"].mean(0)); a2.plot(x, gr / gr.max() * np.exp(g.mean(0)).max(), color="tab:purple", lw=1, ls="--", label="breathing (peak scaled to pupil axis max)")
    a2.axvline(1, color="tab:purple", lw=1, alpha=.7); a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlim(0.25, 4)
    a2.set_xticks([.25, .5, 1, 2, 4]); a2.set_xticklabels(["0.25", "0.5", "1", "2", "4"]); a2.xaxis.set_minor_formatter(plt.NullFormatter())
    a2.set_xlabel("frequency / the person's own breathing frequency  (1 = breathing peak)"); a2.set_ylabel("power relative to each person's level\nat 0.5-2x breathing (geometric mean)")
    a2.set_title(f"B. Group-average pupil spectrum aligned to breathing (n = {len(D)}; band = 2 s.e.)", fontsize=10); a2.legend(fontsize=8); a2.grid(alpha=.3, which="both")
    a3.hist(sur, bins=30, color="tab:blue", alpha=.4, label="shuffled-breathing group means (500)")
    a3.axvline(obs, color="tab:red", lw=2.5, label=f"observed {obs:.3f} (shuffled 95th pct {np.percentile(sur,95):.3f})")
    a3.set_xlabel("group-mean coherence at own breathing frequency"); a3.set_ylabel("count of 500 shuffles"); a3.set_title("C. Group mean coherence vs shuffled-breathing distribution", fontsize=10)
    a3.legend(fontsize=8); a3.grid(alpha=.3)
    fig.suptitle("Kluger, Gross & Keitel 2024 resting-state data (5 min, fixation): pupil-breathing coupling across participants", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(os.path.join(HERE, "figs", "kluger_coupling.png"), dpi=130); print("saved figs/kluger_coupling.png")

    # example figure: clean subject. choose lowest interpolation among people with regular breathing (IBI SD small) and above-threshold coherence if any
    cand = sorted([d for d in D if d["pct_interp"] < 6], key=lambda d: -d["coh"])   # clean recording with the clearest coupling (an optimistic example, by construction)
    ex = cand[0]; r = load(os.path.join(HERE, f"data/kluger/preproc/A{ex['sub']}.mat"))
    t0 = 120; sl = slice(int(t0 * 600), int((t0 + 60) * 600)); t = np.arange(sl.start, sl.stop) / 600
    fig, ax = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    ax[0].plot(t, r["raw"][sl], color="0.5", lw=0.7, label="pupil, raw (as recorded)"); ax[0].plot(t, r["pint"][sl], color="k", lw=0.9, label="pupil, blinks/outliers interpolated (authors)")
    ax[0].set_ylabel("pupil area, EyeLink analog\noutput (V; arbitrary scale)"); ax[0].legend(loc="upper right", fontsize=8)
    z = lambda x: (x - x.mean()) / x.std()
    ax[1].plot(t, z(signal.sosfiltfilt(signal.butter(2, [0.05, 1.0], btype="bandpass", fs=600, output="sos"), r["pint"]))[sl], color="tab:blue", lw=0.9)
    ax[1].set_ylabel("pupil, 0.05-1 Hz zero-phase\n(display only; z-score)")
    ax[2].plot(t, r["res"][sl], color="tab:purple", lw=1.0); ax[2].set_ylabel("breathing belt\n(authors' 0.01-10 Hz filtered; V)"); ax[2].set_xlabel("time in recording (s)")
    ax[0].set_title(f"Kluger et al. participant {ex['sub']} (a deliberately favourable example: clean recording, strong coupling)\n{ex['pct_interp']:.1f}% of pupil samples interpolated, breathing {ex['rate']:.0f}/min, coherence at breathing {ex['coh']:.2f} (own time-shift surrogate 95th pct {ex['thr']:.2f})", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "kluger_example.png"), dpi=120); print("saved figs/kluger_example.png, example subject", ex["sub"])
    json.dump({d["sub"]: {k: float(d[k]) for k in ("pct_interp", "pct_blinkwin", "nblink", "n_nonfinite_raw", "n_le0_raw", "longest_gap_s", "f_resp", "rate", "n_breaths", "ibi_sd", "ratio", "coh", "thr", "raw_min", "raw_max", "raw_median")} for d in D},
              open(os.path.join(HERE, "analysis", "kluger_group.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
