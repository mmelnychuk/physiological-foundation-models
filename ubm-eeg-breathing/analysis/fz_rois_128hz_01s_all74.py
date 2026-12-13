"""[ALL-74 version: every ds003969 participant with a Resp channel in prepped_clean/; one ROI per process] Fz bands and ratios versus respiratory phase, matching Melnychuk et al. 2021 spectral settings: 128 Hz, 1-s (128-sample) windows, 90% overlap (0.1-s step).
Run from ~/fm-finetune/ubm.  Runs of consecutive eeg_clean & resp_clean 8-s windows; Fz resampled 200 -> 128 Hz (resample_poly 16/25); sample-level Hilbert phase of the 16 Hz belt (resp_patch)
interpolated (complex) to each window centre; 10 equal phase bins (36 deg) as in the previous analysis; per-block mean removed; 2,000 within-block circular shifts as null.
Also: 60 phase bins (6 deg, the paper's bin width), linear (non-log) metrics, and the earlier 200 Hz / 0.5-s-step design for comparison."""
import json, glob, os, numpy as np
from scipy import signal as ss
FS0 = 200; FS = 128; FZ = 37; NPERM = int(os.environ.get('NPERM', 2000)); MIN_SEC = 150.0
BANDS = {"delta": (1, 3), "theta": (3, 7), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}
METRICS = ["delta", "theta", "alpha", "beta", "gamma", "theta_beta", "alpha_delta"]
def runs_of(d):
    ok = d["eeg_clean"].astype(bool) & d["resp_clean"].astype(bool); st = d["starts_s"]; n = len(st); i = 0
    while i < n:
        if not ok[i]: i += 1; continue
        j = i
        while j + 1 < n and ok[j + 1] and abs(st[j + 1] - st[j] - 8) < 1e-3: j += 1
        yield i, j; i = j + 1
def spectra(sig, fs, step_s, starts=None):
    """sig: (n_ch, n_samples). Power per electrode averaged across electrodes. returns metric -> linear values per window, centre times"""
    L = fs; w = ss.get_window("hann", L); fr = np.fft.rfftfreq(L, 1 / fs); bm = {k: (fr >= a) & (fr <= b) for k, (a, b) in BANDS.items()}
    dur = sig.shape[1] / fs
    if starts is None:
        tc = np.arange(0.5, dur - 0.5 + 1e-9, step_s); s0 = np.round((tc - 0.5) * fs).astype(int)
    else:
        s0, tc = starts
    idx = s0[:, None] + np.arange(L)[None, :]
    seg = sig[:, idx]                                   # (n_ch, n_win, L)
    seg = (seg - seg.mean(-1, keepdims=True)) * w
    P = (np.abs(np.fft.rfft(seg, axis=-1)) ** 2).mean(0)  # average power across electrodes
    pw = {k: P[:, m].mean(1) for k, m in bm.items()}
    out = {k: pw[k] for k in BANDS}; out["theta_beta"] = pw["theta"] / pw["beta"]; out["alpha_delta"] = pw["alpha"] / pw["delta"]
    return out, tc
def block_runs(path, mode, chans):
    d = np.load(path); res = []
    for i, j in runs_of(d):
        fz = np.concatenate([d["x"][k][chans].astype(np.float64) for k in range(i, j + 1)], axis=1)
        belt = d["resp_patch"][i:j + 1].reshape(-1).astype(np.float64)          # 16 Hz
        if mode == "paper":
            fz = ss.resample_poly(fz, 16, 25, axis=1); met, tc = spectra(fz, FS, 0.1)
            pb = np.exp(1j * np.angle(ss.hilbert(belt))); tb = np.arange(len(belt)) / 16.0 + 1 / 32.0   # sample centres
            z = np.interp(tc, tb, pb.real) + 1j * np.interp(tc, tb, pb.imag); ang = np.angle(z)
        else:   # earlier design: 200 Hz, 0.5-s step, patch-mean phase from phase_sc; windows centred on patch centres (p + 0.5) * 0.5 s
            L = FS0; s0s = []; tcl = []
            for p_ in range(int(round(fz.shape[1] / FS0 / 0.5))):
                c = int((p_ + 0.5) * 0.5 * FS0); s0 = c - L // 2
                if s0 < 0 or s0 + L > fz.shape[1]: continue
                s0s.append(s0); tcl.append((p_ + 0.5) * 0.5)
            met, tc = spectra(fz, FS0, 0.5, starts=(np.array(s0s), np.array(tcl)))
            ph = np.arctan2(d["phase_sc"][i:j + 1, :, 0], d["phase_sc"][i:j + 1, :, 1]).reshape(-1)
            pc = (np.arange(len(ph)) + 0.5) * 0.5
            ang = ph[np.round((tc - 0.25) / 0.5).astype(int)]
        res.append((met, ang, (j - i + 1) * 8.0))
    return res
def build(mode, chans):
    subs = {}
    for f in sorted(glob.glob("prepped_clean/sub-*_*.npz")):
        if "resp_clean" not in np.load(f).files: continue
        s, t = os.path.basename(f)[:-4].split("_"); rr = block_runs(f, mode, chans)
        rr = [r for r in rr if len(r[1]) >= 20]
        if rr: subs.setdefault(s, {})[t] = rr
    return subs
def binprofiles_all_shifts(vals, ang, nb, shifts):
    """vals (n,), ang (n,) -> (len(shifts), nb) bin means for each circular shift of ang (vectorised over shifts)"""
    n = len(vals); shifts = np.asarray(shifts)
    b = np.minimum(((ang + np.pi) / (2 * np.pi) * nb).astype(int), nb - 1)
    idx = (np.arange(n)[None, :] - shifts[:, None]) % n          # rolled angle index
    B = b[idx]                                                   # (S, n)
    S = len(shifts); out = np.full((S, nb), np.nan)
    for k in range(nb):
        m = B == k; cnt = m.sum(1); sm = (m * vals[None, :]).sum(1); out[:, k] = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
    return out
def sin_acc(vals, ang, shifts, chunk=400):
    """Normal-equation sums for OLS of vals on [1, cos(phi), sin(phi)] with phi circularly shifted: returns Sxx (S,3,3), Sxy (S,3)."""
    n = len(vals); shifts = np.asarray(shifts); S = len(shifts); Sxx = np.zeros((S, 3, 3)); Sxy = np.zeros((S, 3)); ca = np.cos(ang); sa = np.sin(ang)
    for a0 in range(0, S, chunk):
        sh = shifts[a0:a0 + chunk]; idx = (np.arange(n)[None, :] - sh[:, None]) % n; C = ca[idx]; Sn = sa[idx]
        Sxx[a0:a0 + chunk, 0, 0] = n; Sxx[a0:a0 + chunk, 0, 1] = C.sum(1); Sxx[a0:a0 + chunk, 0, 2] = Sn.sum(1)
        Sxx[a0:a0 + chunk, 1, 1] = (C * C).sum(1); Sxx[a0:a0 + chunk, 1, 2] = (C * Sn).sum(1); Sxx[a0:a0 + chunk, 2, 2] = (Sn * Sn).sum(1)
        Sxy[a0:a0 + chunk, 0] = vals.sum(); Sxy[a0:a0 + chunk, 1] = C @ vals; Sxy[a0:a0 + chunk, 2] = Sn @ vals
    Sxx[:, 1, 0] = Sxx[:, 0, 1]; Sxx[:, 2, 0] = Sxx[:, 0, 2]; Sxx[:, 2, 1] = Sxx[:, 1, 2]
    return Sxx, Sxy
def hotelling_multi(c, s):  # c, s: (Q, N) -> T2 (Q,)
    Q, N = c.shape; m = np.stack([c.mean(1), s.mean(1)], 1); dc = c - m[:, :1]; ds = s - m[:, 1:]
    s11 = (dc * dc).sum(1) / (N - 1); s22 = (ds * ds).sum(1) / (N - 1); s12 = (dc * ds).sum(1) / (N - 1); det = s11 * s22 - s12 ** 2
    return N * (m[:, 0] ** 2 * s22 - 2 * m[:, 0] * m[:, 1] * s12 + m[:, 1] ** 2 * s11) / det
def anova_F_multi(M):  # M: (Q, n, k)
    n, k = M.shape[1:]; gm = M.mean((1, 2)); ss_b = n * ((M.mean(1) - gm[:, None]) ** 2).sum(1); ss_s = k * ((M.mean(2) - gm[:, None]) ** 2).sum(1)
    ss_t = ((M - gm[:, None, None]) ** 2).sum((1, 2)); ss_e = ss_t - ss_b - ss_s
    return (ss_b / (k - 1)) / (ss_e / ((k - 1) * (n - 1)))
def anova_F(M):
    n, k = M.shape; gm = M.mean(); ss_b = n * ((M.mean(0) - gm) ** 2).sum(); ss_s = k * ((M.mean(1) - gm) ** 2).sum(); ss_t = ((M - gm) ** 2).sum(); ss_e = ss_t - ss_b - ss_s
    return (ss_b / (k - 1)) / (ss_e / ((k - 1) * (n - 1)))
def rayleigh(ang):
    n = len(ang); R = abs(np.mean(np.exp(1j * ang))); z = n * R ** 2
    p = np.exp(-z) * (1 + (2 * z - z ** 2) / (4 * n) - (24 * z - 132 * z ** 2 + 76 * z ** 3 - 9 * z ** 4) / (288 * n ** 2)); return R, float(min(max(p, 0), 1))
def analyse(subs, tasks, metric, nb, logform, seed, do_sin=False, subset=None):
    P = {}
    for s, bl in subs.items():
        if subset is not None and s not in subset: continue
        rr = [(m, a, sec) for t, runs in bl.items() if tasks is None or t in tasks for (m, a, sec) in runs]
        if sum(r[2] for r in rr) >= MIN_SEC: P[s] = rr
    names = sorted(P); NS = len(names)
    if NS < 4: return None
    cent = (np.arange(nb) + 0.5) / nb * 2 * np.pi - np.pi
    rng = np.random.default_rng(seed)
    # shifts: per run, 0 for observed, then NPERM random
    shifts = []
    for s in names:
        L = [len(a) for _, a, _ in P[s]]; shifts.append([[0] + [int(rng.integers(1, l)) for _ in range(NPERM)] for l in L])
    M = np.zeros((NPERM + 1, NS, nb)); CS = np.zeros((NPERM + 1, NS, 2)) if do_sin else None
    for si, s in enumerate(names):
        acc = np.zeros((NPERM + 1, nb)); wt = np.zeros((NPERM + 1, nb))
        if do_sin: SXX = np.zeros((NPERM + 1, 3, 3)); SXY = np.zeros((NPERM + 1, 3))
        for ri, (met, ang, sec) in enumerate(P[s]):
            v = np.log(met[metric]) if logform else met[metric]; v = v - v.mean()
            bm = binprofiles_all_shifts(v, ang, nb, shifts[si][ri]); ok = ~np.isnan(bm)
            acc += np.where(ok, bm, 0) * len(v); wt += ok * len(v)
            if do_sin: a_, b_ = sin_acc(v, ang, shifts[si][ri]); SXX += a_; SXY += b_
        M[:, si] = acc / np.maximum(wt, 1)
        if do_sin: CS[:, si] = np.linalg.solve(SXX, SXY[..., None])[:, 1:, 0]
    F = anova_F_multi(M)
    def h1(prof):
        prof = prof - prof.mean(1, keepdims=True); z = (prof * np.exp(1j * cent)).sum(1) * 2 / nb; return np.abs(z), np.angle(z)
    A, PH = h1(M.reshape(-1, nb)); A = A.reshape(NPERM + 1, NS); PH = PH.reshape(NPERM + 1, NS)
    amp = A.mean(1); R, rp = rayleigh(PH[0]); mu = np.angle(np.mean(np.exp(1j * PH[0])))
    Md = M[0] - M[0].mean(1, keepdims=True)
    sin = None
    if do_sin:
        c, s_ = CS[..., 0], CS[..., 1]; Ai = np.hypot(c, s_); ph_i = np.arctan2(s_, c)
        mc, ms = c.mean(1), s_.mean(1); Ag = np.hypot(mc, ms); T2 = hotelling_multi(c, s_)
        Fh = (NS - 2) / (2 * (NS - 1)) * T2[0]; from scipy.stats import f as fdist
        meanA = Ai.mean(1); pi = (1 + (Ai[1:] >= Ai[0]).sum(0)) / (1 + NPERM); zi = (Ai[0] - Ai[1:].mean(0)) / Ai[1:].std(0)
        sin = dict(model="y = b0 + c*cos(phi) + s*sin(phi) per participant (OLS, run-demeaned y, same windows and same circular shifts as binned analysis)", sin_amp_units="log units per radian-cycle (zero-to-peak)" if logform else "linear ratio/power units, zero-to-peak",
            c_per_participant={n_: round(float(v), 5) for n_, v in zip(names, c[0])}, s_per_participant={n_: round(float(v), 5) for n_, v in zip(names, s_[0])},
            A_per_participant={n_: round(float(v), 5) for n_, v in zip(names, Ai[0])}, theta_deg_per_participant={n_: round(float(np.degrees(v)), 1) for n_, v in zip(names, ph_i[0])},
            A_group=round(float(Ag[0]), 5), A_group_null_mean=round(float(Ag[1:].mean()), 5), theta_group_deg=round(float(np.degrees(np.arctan2(ms[0], mc[0]))), 1), p_sin_group_amp=round(float((1 + (Ag[1:] >= Ag[0]).sum()) / (1 + NPERM)), 4),
            mean_c=round(float(mc[0]), 5), mean_s=round(float(ms[0]), 5),
            hotelling_T2=round(float(T2[0]), 3), hotelling_F=round(float(Fh), 3), hotelling_df=[2, NS - 2], p_hotelling_parametric=round(float(fdist.sf(Fh, 2, NS - 2)), 4), p_sin_hotelling=round(float((1 + (T2[1:] >= T2[0]).sum()) / (1 + NPERM)), 4),
            mean_A_within=round(float(meanA[0]), 5), mean_A_within_null_mean=round(float(meanA[1:].mean()), 5), p_sin_within_amp=round(float((1 + (meanA[1:] >= meanA[0]).sum()) / (1 + NPERM)), 4),
            p_i_per_participant={n_: round(float(v), 4) for n_, v in zip(names, pi)}, n_participants_p_lt_05=int((pi < 0.05).sum()), frac_participants_p_lt_05=round(float((pi < 0.05).mean()), 3),
            mean_z_A_vs_own_null=round(float(zi.mean()), 3), z_A_per_participant={n_: round(float(v), 2) for n_, v in zip(names, zi)})
    return dict(sinusoid=sin, n_participants=NS, participants=names, n_bins=nb, clean_seconds_per_participant={s: round(float(sum(r[2] for r in P[s])), 1) for s in names},
        bin_centres_deg=[round(float(np.degrees(c)), 1) for c in cent], group_mean_demeaned=[round(float(v), 5) for v in Md.mean(0)], group_sem=[round(float(v), 5) for v in Md.std(0, ddof=1) / np.sqrt(NS)],
        RM_ANOVA_F=round(float(F[0]), 3), df=[nb - 1, (nb - 1) * (NS - 1)], p_circular_shift=round(float((1 + (F[1:] >= F[0]).sum()) / (1 + NPERM)), 4),
        first_harmonic_amp_mean=round(float(amp[0]), 4), first_harmonic_amp_null_mean=round(float(amp[1:].mean()), 4), first_harmonic_amp_p=round(float((1 + (amp[1:] >= amp[0]).sum()) / (1 + NPERM)), 4),
        preferred_phase_deg_per_participant={s: round(float(np.degrees(p)), 1) for s, p in zip(names, PH[0])}, preferred_phase_amp_per_participant={s: round(float(a), 4) for s, a in zip(names, A[0])},
        group_circular_mean_deg=round(float(np.degrees(mu)), 1), group_R=round(float(R), 3), rayleigh_p=round(rp, 4), participant_profiles_demeaned=Md.round(5).tolist())
SETS = {"all_blocks": None, "meditation_blocks": ("med1breath", "med2"), "thinking_blocks": ("think1", "think2")}
import mne, sys
NAMES = list(mne.channels.make_standard_montage("biosemi64").ch_names)
ROIS = {"fz": ["Fz"], "fz_cluster": ["Fz", "F1", "F2", "AFz", "FCz"], "acc_midline": ["FCz", "FC1", "FC2", "Cz"], "global64": list(NAMES)}
roi = sys.argv[1]; chn = ROIS[roi]; chans = [NAMES.index(c) for c in chn]
import csv
PT = {r["participant_id"]: r for r in csv.DictReader(open("splits/participants_ds003969.tsv"), delimiter="\t")}
GROUPS = {"meditators": {s for s, r in PT.items() if r["group"] != "ctr"}, "controls": {s for s, r in PT.items() if r["group"] == "ctr"}}
out = {"description": __doc__, "roi": roi, "roi_channels": {"names": chn, "indices": chans}, "group_definition": {"meditators": "group in {htr, tm, vip, sny}", "controls": "group == ctr"}, "results": {}, "group_results": {}}
paper = build("paper", chans)
DES = [("paper_128Hz_0.1s_10bins_log", 10, True), ("paper_128Hz_0.1s_10bins_linear", 10, False), ("paper_128Hz_0.1s_60bins_log", 60, True)]
if os.environ.get("QUICK"): DES = DES[:1]; METRICS = ["theta_beta", "alpha"]
for design, nb, logf in DES:
    for setname, tasks in SETS.items():
        for m in METRICS:
            r = analyse(paper, tasks, m, nb, logf, seed=20261212, do_sin=(nb == 10))
            out["results"].setdefault(design, {}).setdefault(setname, {})[m] = r
            if r: print(roi, design, setname, m, r["n_participants"], "F", r["RM_ANOVA_F"], "p", r["p_circular_shift"], "| amp", r["first_harmonic_amp_mean"], "null", r["first_harmonic_amp_null_mean"], "p", r["first_harmonic_amp_p"], "| mean ang", r["group_circular_mean_deg"], "R", r["group_R"], "rayl", r["rayleigh_p"], ("| SIN Ag %s p %s hot p %s withinA p %s nsig %s" % (r["sinusoid"]["A_group"], r["sinusoid"]["p_sin_group_amp"], r["sinusoid"]["p_sin_hotelling"], r["sinusoid"]["p_sin_within_amp"], r["sinusoid"]["n_participants_p_lt_05"])) if r["sinusoid"] else "", flush=True)
    json.dump(out, open(os.environ.get("OUTFILE", f"results/fz_rois_128hz_01s_all74_{roi}.json"), "w"), indent=1)
for gname, gset in GROUPS.items():
    for setname, tasks in SETS.items():
        for m in METRICS:
            r = analyse(paper, tasks, m, 10, True, seed=20261213, do_sin=True, subset=gset)
            out["group_results"].setdefault(gname, {}).setdefault(setname, {})[m] = r
            if r: print("GROUP", roi, gname, setname, m, r["n_participants"], "F", r["RM_ANOVA_F"], "p", r["p_circular_shift"], "| SIN Ag", r["sinusoid"]["A_group"], "p", r["sinusoid"]["p_sin_group_amp"], "hot p", r["sinusoid"]["p_sin_hotelling"], "withinA p", r["sinusoid"]["p_sin_within_amp"], "nsig", r["sinusoid"]["n_participants_p_lt_05"], flush=True)
os.makedirs("results", exist_ok=True); json.dump(out, open(os.environ.get("OUTFILE", f"results/fz_rois_128hz_01s_all74_{roi}.json"), "w"), indent=1); print("saved", roi)
