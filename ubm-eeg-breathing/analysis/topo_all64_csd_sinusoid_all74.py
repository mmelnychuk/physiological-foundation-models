"""CSD variant. All-64-electrode respiratory-phase sinusoid coupling (all blocks, every ds003969 participant with Resp in prepped_clean/), 128 Hz / 1-s Hann windows / 0.1-s step,
unbinned OLS y = b0 + c cos(phi) + s sin(phi) (y = log band power or log ratio per electrode, demeaned per contiguous run) against NPERM block-level circular shifts
(the same shift per run is applied to all electrodes and indices, so spatial dependence is preserved).  Run from ~/fm-finetune/ubm.
(a) group phase-consistent amplitude A_group = |(mean c, mean s)|; (b) within-participant null-normalised z_i = (A_i - null mean_i)/null SD_i, group mean z.  BH-FDR across the 64 electrodes per index."""
import json, glob, os, sys, numpy as np, mne
from scipy import signal as ss
NPERM = int(os.environ.get("NPERM", 2000)); FS = 128; MIN_SEC = 150.0
BANDS = {"delta": (1, 3), "theta": (3, 7), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}
METRICS = ["delta", "theta", "alpha", "beta", "gamma", "theta_beta", "alpha_delta"]
NAMES = list(mne.channels.make_standard_montage("biosemi64").ch_names); NC = 64; NM = len(METRICS)
# ---- spherical-spline surface Laplacian (CSD) operator, biosemi64 montage, MNE defaults (stiffness 4, lambda2 1e-5, 50 Legendre terms)
mont = mne.channels.make_standard_montage("biosemi64"); info = mne.create_info(NAMES, 200.0, "eeg"); info.set_montage(mont)
_E = np.eye(NC); _raw = mne.io.RawArray(np.concatenate([_E, np.zeros((NC, 8))], axis=1), info.copy(), verbose=False)
L = mne.preprocessing.compute_current_source_density(_raw, verbose=False).get_data()[:, :NC].copy()   # function returns a copy   # columns = CSD of unit impulses
CSD_CHECK = {}
w = ss.get_window("hann", FS); fr = np.fft.rfftfreq(FS, 1 / FS); BM = {k: (fr >= a) & (fr <= b) for k, (a, b) in BANDS.items()}
def runs_of(d):
    ok = d["eeg_clean"].astype(bool) & d["resp_clean"].astype(bool); st = d["starts_s"]; n = len(st); i = 0
    while i < n:
        if not ok[i]: i += 1; continue
        j = i
        while j + 1 < n and ok[j + 1] and abs(st[j + 1] - st[j] - 8) < 1e-3: j += 1
        yield i, j; i = j + 1
def run_series(sig, tc):
    """sig (64, T) at 128 Hz -> V (n_win, NM*64) log band power / log ratio per electrode, metric-major."""
    s0 = np.round((tc - 0.5) * FS).astype(int); out = np.zeros((len(tc), NM * NC))
    for a in range(0, len(tc), 800):
        idx = s0[a:a + 800, None] + np.arange(FS)[None, :]; seg = sig[:, idx]; seg = (seg - seg.mean(-1, keepdims=True)) * w
        P = np.abs(np.fft.rfft(seg, axis=-1)) ** 2; lp = {k: np.log(P[:, :, m].mean(-1)) for k, m in BM.items()}   # (64, nw)
        lp["theta_beta"] = lp["theta"] - lp["beta"]; lp["alpha_delta"] = lp["alpha"] - lp["delta"]
        for mi, m in enumerate(METRICS): out[a:a + 800, mi * NC:(mi + 1) * NC] = lp[m].T
    return out
parts = {}
for f in sorted(glob.glob("prepped_clean/sub-*_*.npz")):
    d = np.load(f)
    if "resp_clean" not in d.files: continue
    s, t = os.path.basename(f)[:-4].split("_")
    for i, j in runs_of(d):
        sig0 = np.concatenate([d["x"][k].astype(np.float64) for k in range(i, j + 1)], axis=1)
        if not CSD_CHECK:
            rr = mne.io.RawArray(sig0, info.copy(), verbose=False); mne.preprocessing.compute_current_source_density(rr, verbose=False); ref = rr.get_data()
            CSD_CHECK.update(block=os.path.basename(f), max_abs_diff=float(np.abs(L @ sig0 - ref).max()), max_abs_signal=float(np.abs(ref).max()), rel=float(np.abs(L @ sig0 - ref).max() / np.abs(ref).max()))
            print("CSD check", CSD_CHECK, flush=True)
        sig = ss.resample_poly(L @ sig0, 16, 25, axis=1)
        belt = d["resp_patch"][i:j + 1].reshape(-1).astype(np.float64); tc = np.arange(0.5, sig.shape[1] / FS - 0.5 + 1e-9, 0.1)
        pb = np.exp(1j * np.angle(ss.hilbert(belt))); tb = np.arange(len(belt)) / 16.0 + 1 / 32.0
        ang = np.angle(np.interp(tc, tb, pb.real) + 1j * np.interp(tc, tb, pb.imag))
        if len(tc) < 20: continue
        V = run_series(sig, tc); V -= V.mean(0); parts.setdefault(s, []).append((V.astype(np.float32), ang, (j - i + 1) * 8.0))
    print("loaded", f, flush=True) if os.environ.get("VERBOSE") else None
names = sorted(s for s in parts if sum(r[2] for r in parts[s]) >= MIN_SEC); N = len(names); print("participants", N, flush=True)
rng = np.random.default_rng(20261215); S = NPERM + 1; NS = NM * NC
A = np.zeros((S, N, NS), np.float32); MC = np.zeros((S, NS)); MS = np.zeros((S, NS))
for pi, s in enumerate(names):
    Sxx = np.zeros((S, 3, 3)); Sxy = np.zeros((S, 3, NS))
    for V, ang, sec in parts[s]:
        n = len(ang); sh = np.r_[0, rng.integers(1, n, NPERM)]; ca = np.cos(ang); sa = np.sin(ang)
        for a0 in range(0, S, 250):
            shc = sh[a0:a0 + 250]; idx = (np.arange(n)[None, :] - shc[:, None]) % n; C = ca[idx]; Sn = sa[idx]
            Sxx[a0:a0 + 250, 0, 0] += n; Sxx[a0:a0 + 250, 0, 1] += C.sum(1); Sxx[a0:a0 + 250, 0, 2] += Sn.sum(1); Sxx[a0:a0 + 250, 1, 1] += (C * C).sum(1); Sxx[a0:a0 + 250, 1, 2] += (C * Sn).sum(1); Sxx[a0:a0 + 250, 2, 2] += (Sn * Sn).sum(1)
            Sxy[a0:a0 + 250, 0] += V.sum(0)[None, :]; Sxy[a0:a0 + 250, 1] += C.astype(np.float32) @ V; Sxy[a0:a0 + 250, 2] += Sn.astype(np.float32) @ V
    Sxx[:, 1, 0] = Sxx[:, 0, 1]; Sxx[:, 2, 0] = Sxx[:, 0, 2]; Sxx[:, 2, 1] = Sxx[:, 1, 2]
    b = np.linalg.solve(Sxx, Sxy); c = b[:, 1]; s_ = b[:, 2]; A[:, pi] = np.hypot(c, s_); MC += c; MS += s_
    print("fitted", s, pi + 1, "/", N, flush=True)
MC /= N; MS /= N; Ag = np.hypot(MC, MS)
mu = A[1:].mean(0); sd = A[1:].std(0); Z = ((A - mu[None]) / sd[None]); Zm = Z.mean(1); Am = A.mean(1)
def pval(stat): return (1 + (stat[1:] >= stat[0][None]).sum(0)) / (1 + NPERM)
pg = pval(Ag); pz = pval(Zm); pa = pval(Am)
def bh(p):
    o = np.argsort(p); n = len(p); q = np.empty(n); prev = 1.0
    for k in range(n - 1, -1, -1): prev = min(prev, p[o[k]] * n / (k + 1)); q[o[k]] = prev
    return q
out = {"description": __doc__, "csd": {"method": "mne.preprocessing.compute_current_source_density, biosemi64 montage, defaults", "operator_check_vs_mne": CSD_CHECK, "note": "input x is the UBM-processor output: robust-scaled per channel"}, "n_participants": N, "participants": names, "n_permutations": NPERM, "channels": NAMES, "metrics": {}}
for mi, m in enumerate(METRICS):
    sl = slice(mi * NC, (mi + 1) * NC); qg = bh(pg[sl]); qz = bh(pz[sl]); qa = bh(pa[sl])
    d = dict(A_group=Ag[0, sl].round(5).tolist(), A_group_null_mean=Ag[1:, sl].mean(0).round(5).tolist(), theta_group_deg=np.degrees(np.arctan2(MS[0, sl], MC[0, sl])).round(1).tolist(), p_group=pg[sl].round(4).tolist(), q_group=qg.round(4).tolist(),
             mean_z=Zm[0, sl].round(4).tolist(), mean_A_within=Am[0, sl].round(5).tolist(), p_within_z=pz[sl].round(4).tolist(), q_within_z=qz.round(4).tolist(), p_within_meanA=pa[sl].round(4).tolist(), q_within_meanA=qa.round(4).tolist())
    d["top_group"] = [dict(ch=NAMES[i], A_group=float(Ag[0, mi * NC + i]), phase_deg=float(np.degrees(np.arctan2(MS[0, mi * NC + i], MC[0, mi * NC + i]))), p=float(pg[mi * NC + i]), q=float(qg[i])) for i in np.argsort(pg[sl])[:8]]
    d["top_within"] = [dict(ch=NAMES[i], mean_z=float(Zm[0, mi * NC + i]), p=float(pz[mi * NC + i]), q=float(qz[i])) for i in np.argsort(pz[sl])[:8]]
    d["n_fdr_sig_group"] = int((qg < 0.05).sum()); d["n_fdr_sig_within"] = int((qz < 0.05).sum()); d["n_uncorr_sig_group"] = int((pg[sl] < 0.05).sum()); d["n_uncorr_sig_within"] = int((pz[sl] < 0.05).sum())
    out["metrics"][m] = d
    print(m, "group FDR-sig", d["n_fdr_sig_group"], "uncorr", d["n_uncorr_sig_group"], "| within FDR-sig", d["n_fdr_sig_within"], "uncorr", d["n_uncorr_sig_within"], "| top group", d["top_group"][0], "| top within", d["top_within"][0], flush=True)
os.makedirs("results", exist_ok=True); json.dump(out, open(os.environ.get("OUTFILE", "results/topo_all64_csd_sinusoid_all74.json"), "w"), indent=1); print("saved")
