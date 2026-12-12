#!/usr/bin/env python3
"""Phase-locking value (PLV) and circular phase analysis, breathing vs pupil, Kluger et al. 2024 resting data (56 people).

SIGN CONVENTION (checked below on synthetic data): phase offset  dphi = phase_pupil - phase_breathing  (Hilbert analytic phase).
  dphi < 0 : pupil LAGS breathing (pupil events come later than the breathing event with the same phase).
  dphi > 0 : pupil LEADS breathing. A pupil that lags by a time tau has dphi = -360 deg * f * tau.
  Phase is only defined modulo 360 deg: 'lags by 270 deg' and 'leads by 90 deg' are the SAME relationship; the data cannot tell them apart.
  Breathing belt polarity (volts up = inhale or exhale) has NOT been verified; if inverted, all offsets shift by 180 deg.
Signals: eyepupil_int and respir (authors' preprocessing), resampled to 16 Hz (resample_poly 4/150, zero-phase anti-alias), then each
person's pupil and breathing are band-passed ZERO-PHASE (sosfiltfilt, Butterworth order 3, applied forward and backward) with the SAME filter
around that person's own breathing-peak frequency f_resp (from analysis/kluger_group.json): f_resp +/- 0.05 Hz (0.10 Hz wide). Identical zero-phase filters on
both signals add no relative phase. First and last 20 s are discarded (filter/Hilbert edge effects). PLV = |mean(exp(i*dphi))| over the remaining samples.
Surrogates: 500 circular shifts of the breathing analytic signal (shift drawn uniformly from 15 s .. N-15 s, as in the coherence analysis); per-person
threshold = 95th percentile. Group test: mean PLV vs 5000 group means where each person's PLV is drawn independently from their own 500 surrogates."""
import json, os, sys
import numpy as np
from scipy import signal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kluger_common as K

FS = 16; HALF_BW = 0.05; ORDER = 3; EDGE_S = 20; NSUR = 500; NGROUP = 5000
rng = np.random.default_rng(0)


def narrow(x, f0):
    sos = signal.butter(ORDER, [f0 - HALF_BW, f0 + HALF_BW], btype="bandpass", fs=FS, output="sos")
    return signal.hilbert(signal.sosfiltfilt(sos, x))


def plv_phase(ap, ab, sl):
    z = np.mean(np.exp(1j * (np.angle(ap[sl]) - np.angle(ab[sl]))))     # mean of exp(i (phi_pupil - phi_breathing))
    return np.abs(z), np.angle(z)


def rayleigh_p(ang):
    n = len(ang); R = np.abs(np.mean(np.exp(1j * ang))); Z = n * R ** 2
    return float(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * R) ** 2)) - (1 + 2 * n))), R


def circ_stats(ang):
    p, R = rayleigh_p(ang); mu = np.angle(np.mean(np.exp(1j * ang)))
    bs = [np.angle(np.mean(np.exp(1j * rng.choice(ang, len(ang))))) for _ in range(5000)]
    d = np.angle(np.exp(1j * (np.array(bs) - mu)))           # bootstrap deviations about mu
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(n=len(ang), mean_deg=float(np.degrees(mu)), R=float(R), rayleigh_p=p, ci95_deg=[float(np.degrees(mu + lo)), float(np.degrees(mu + hi))])


def selftest():
    """Synthetic check of the sign convention: pupil = breathing delayed by 1 s at 0.25 Hz => pupil LAGS by 90 deg => dphi = -90 deg."""
    t = np.arange(0, 300, 1 / FS); f = 0.25
    b = np.cos(2 * np.pi * f * t) + 0.3 * rng.standard_normal(len(t)); p = np.cos(2 * np.pi * f * (t - 1.0)) + 0.3 * rng.standard_normal(len(t))
    sl = slice(EDGE_S * FS, -EDGE_S * FS); plv, ph = plv_phase(narrow(p, f), narrow(b, f), sl)
    fc, Pxy = signal.csd(b, p, fs=FS, nperseg=60 * FS); ib = np.argmin(np.abs(fc - f))
    return dict(plv=float(plv), hilbert_dphi_deg=float(np.degrees(ph)), scipy_csd_x_breath_y_pupil_angle_deg=float(np.degrees(np.angle(Pxy[ib]))))


def main():
    st = selftest(); print("SELF-TEST (pupil = breathing delayed 1 s at 0.25 Hz, i.e. pupil lags by 90 deg):", st)
    assert abs(st["hilbert_dphi_deg"] + 90) < 5 and abs(st["scipy_csd_x_breath_y_pupil_angle_deg"] + 90) < 15
    G = json.load(open(os.path.join(K.HERE, "analysis", "kluger_group.json")))
    out = {}; sur_all = {}
    for sid, g in G.items():
        raw, pint, res = K.load_raw(os.path.join(K.HERE, f"data/kluger/preproc/A{sid}.mat"))
        p16, r16 = signal.resample_poly(pint, 4, 150), signal.resample_poly(res, 4, 150); f0 = g["f_resp"]
        ap, ab = narrow(p16, f0), narrow(r16, f0); n = len(p16); sl = slice(EDGE_S * FS, n - EDGE_S * FS)
        plv, ph = plv_phase(ap, ab, sl)
        sur = np.array([plv_phase(ap, np.roll(ab, int(rng.integers(15 * FS, n - 15 * FS))), sl)[0] for _ in range(NSUR)])
        thr = float(np.percentile(sur, 95)); sur_all[sid] = sur
        out[sid] = dict(f_resp=f0, plv=float(plv), mean_dphi_deg=float(np.degrees(ph)), thr=thr, above=bool(plv > thr), sur_mean=float(sur.mean()),
                        pct_interp=g["pct_interp"], coh=g["coh"], lag_s_if_lagging=float(((-ph) % (2 * np.pi)) / (2 * np.pi * f0)), period_s=1 / f0)
    ids = list(out); plv = np.array([out[s]["plv"] for s in ids]); above = np.array([out[s]["above"] for s in ids])
    dphi = np.radians([out[s]["mean_dphi_deg"] for s in ids]); fr = np.array([out[s]["f_resp"] for s in ids])
    grp = np.array([np.mean([rng.choice(sur_all[s]) for s in ids]) for _ in range(NGROUP)])
    summ = dict(n=len(ids), n_above_own_95=int(above.sum()), expected_by_chance=len(ids) * 0.05, group_mean_plv=float(plv.mean()), group_median_plv=float(np.median(plv)),
                shuffled_group_mean=float(grp.mean()), shuffled_group_95=float(np.percentile(grp, 95)), p_group=float((1 + (grp >= plv.mean()).sum()) / (NGROUP + 1)),
                circ_all=circ_stats(dphi), circ_sig_plv=circ_stats(dphi[above]),
                corr_plv_coh=float(np.corrcoef(plv, [out[s]["coh"] for s in ids])[0, 1]))
    lo = np.array([out[s]["pct_interp"] for s in ids]) < 20
    summ["under20pct_interp"] = dict(n=int(lo.sum()), n_above=int(above[lo].sum()), group_mean_plv=float(plv[lo].mean()), circ=circ_stats(dphi[lo]))
    # equivalent timing: group-mean dphi as a time offset at the median breathing frequency
    mu = np.radians(summ["circ_all"]["mean_deg"]); f_med = float(np.median(fr)); T = 1 / f_med
    summ["timing_at_median_breathing_freq"] = dict(f_med_hz=f_med, period_s=T, if_pupil_leads_s=float((mu % (2 * np.pi)) / (2 * np.pi) * T),
                                                   if_pupil_lags_s=float(((-mu) % (2 * np.pi)) / (2 * np.pi) * T))
    json.dump(dict(selftest=st, summary=summ, per_person=out, bandwidth=f"f_resp +/- {HALF_BW} Hz, Butterworth order {ORDER}, zero-phase"), open(os.path.join(K.HERE, "results", "kluger_plv.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    figure(out, ids, plv, above, dphi, grp, summ)


def figure(out, ids, plv, above, dphi, grp, summ):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    thr = np.array([out[s]["thr"] for s in ids]); o = np.argsort(plv)[::-1]
    fig = plt.figure(figsize=(24, 9)); gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.25, 0.9]); ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1], projection="polar"); ax3 = fig.add_subplot(gs[2])
    x = np.arange(len(ids)); ax1.bar(x, plv[o], color=np.where(above[o], "tab:red", "tab:grey"), alpha=0.8)
    ax1.scatter(x, thr[o], marker="_", s=90, color="k", zorder=3, label="own 95th percentile of 500 time-shifted-breathing surrogates")
    ax1.set_xticks(x); ax1.set_xticklabels([ids[i] for i in o], rotation=90, fontsize=6)
    ax1.set_xlabel("participant (sorted by PLV)"); ax1.set_ylabel("phase-locking value (PLV), 0 = no locking, 1 = perfect\n(higher = stronger breathing-pupil phase locking)")
    ax1.set_title(f"(a) PLV per participant: {summ['n_above_own_95']} of {summ['n']} above own threshold (red)\n(chance: about {summ['expected_by_chance']:.1f})", fontsize=10)
    ax1.legend(fontsize=8, loc="upper right")
    ax2.set_theta_zero_location("E"); ax2.set_theta_direction(1)      # standard: positive angle counter-clockwise
    ax2.scatter(dphi[~above], plv[~above], color="tab:grey", s=25, alpha=0.7, label="PLV not above own threshold"); ax2.scatter(dphi[above], plv[above], color="tab:red", s=35, label="PLV above own threshold")
    c = summ["circ_all"]; mu = np.radians(c["mean_deg"]); ax2.annotate("", xy=(mu, c["R"]), xytext=(0, 0), arrowprops=dict(color="k", lw=3)); ax2.set_rmax(1.0)
    ax2.set_title(f"(b) Mean phase offset per participant: angle = phase(pupil) - phase(breathing), radius = PLV\n"
                  f"black arrow: circular mean {c['mean_deg']:+.0f} deg (95% bootstrap CI {c['ci95_deg'][0]:+.0f} to {c['ci95_deg'][1]:+.0f}), R = {c['R']:.2f}, Rayleigh p = {c['rayleigh_p']:.3g}, n = {c['n']}", fontsize=10, pad=22)
    ax2.text(0.5, -0.1, "counter-clockwise (+ angle): pupil LEADS breathing        clockwise (- angle): pupil LAGS breathing\n(-90 deg = pupil peak one quarter breath cycle AFTER breathing peak; phase is modulo 360 deg; belt polarity unverified)",
             transform=ax2.transAxes, ha="center", va="top", fontsize=8)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.95, 1.05), fontsize=8)
    ax3.hist(grp, bins=40, color="tab:blue", alpha=0.45, label="group mean PLV, breathing time-shifted (5000 draws)"); ax3.axvline(plv.mean(), color="tab:red", lw=3, label=f"observed group mean PLV {plv.mean():.3f}")
    ax3.axvline(summ["shuffled_group_95"], color="k", ls="--", label=f"shuffled 95th percentile {summ['shuffled_group_95']:.3f}")
    ax3.set_xlabel("group-mean PLV (higher = stronger locking)"); ax3.set_ylabel("count of 5000 shuffled group means"); ax3.legend(fontsize=8, loc="upper right")
    ax3.set_title(f"(c) Group mean PLV vs time-shifted breathing (p = {summ['p_group']:.4f})", fontsize=10)
    fig.suptitle("Kluger et al. 2024 resting data, N = 56: breathing-pupil phase locking at each person's own breathing frequency (f +/- 0.05 Hz, zero-phase band-pass, Hilbert phase)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96)); fig.savefig(os.path.join(K.HERE, "figs", "kluger_phase_locking.png"), dpi=130); print("saved figs/kluger_phase_locking.png")


if __name__ == "__main__":
    main()
