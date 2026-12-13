"""Experiments 2/3 Stage 1, step 2: window-level feature extraction and frozen-UBM embedding cache.  Run from ~/fm-finetune/ubm.
Windows: every eeg_clean window (8 s, 200 Hz, 64 ch; the prepped_clean windows are 8 s, 16 patches of 0.5 s, NOT 16 s / 32 patches) of the 70 participants in splits/all70_stratified_split.json.
  eeg_resp = eeg_clean & resp_clean is the primary set; eeg_clean is used for the Experiment 2 sensitivity analysis.
Writes results/exp23_features.npz (meta, EEG band-power features, breathing features) and results/exp23_frozen_ubm_emb.npz (channel-mean token per 0.5-s patch, float16)."""
import json, os, time, numpy as np
from scipy.signal import welch
T0 = time.time(); log = lambda *s: print(f"[{(time.time()-T0)/60:6.1f} min]", *s, flush=True)
sp = json.load(open("splits/all70_stratified_split.json")); TASKS = ["med1breath", "med2", "think1", "think2"]
FS = 200; BANDS = dict(delta=(1, 3), theta=(3, 7), alpha=(8, 12), beta=(13, 30), gamma=(30, 45))
BNAMES = [f"{b}" for b in BANDS] + ["theta_over_beta", "alpha_over_delta"]
BF_NAMES = ["rate_psd_bpm", "rate_phase_slope_bpm", "instfreq_sd_bpm", "instfreq_iqr_bpm", "amp_rms_z", "amp_iqr_z", "amp_range_z", "mean_sin_phi", "mean_cos_phi", "inhale_frac_phase", "inhale_frac_deriv", "spec_concentration", "spec_entropy"]
def band_feats(x):   # x (n, 64, 1600) -> (n, 7*64) log band power, band-major; Welch 2-s Hann segments, 50% overlap
    f, P = welch(x.astype(np.float32), fs=FS, nperseg=400, noverlap=200, axis=-1); lp = []
    for lo, hi in BANDS.values(): m = (f >= lo) & (f <= hi); lp.append(np.log(P[..., m].mean(-1) + 1e-12))
    lp = np.stack(lp, 1); r1 = lp[:, 1] - lp[:, 3]; r2 = lp[:, 2] - lp[:, 0]   # log(theta/beta), log(alpha/delta)
    return np.concatenate([lp.reshape(len(x), -1), r1, r2], 1).astype(np.float32)
def breath_feats(rp, sc):   # rp (16, 8) 16 Hz belt samples of this window (block-z-scored); sc (16, 2) (sin, cos) of the Hilbert phase at the 16 patches.  Uses only this window.
    s = rp.reshape(-1).astype(np.float64); n = len(s); fs = 16.0; sd = s - s.mean(); P = np.abs(np.fft.rfft(sd * np.hanning(n), 1024)) ** 2; f = np.fft.rfftfreq(1024, 1 / fs)
    m = (f >= 0.05) & (f <= 0.6); fpk = f[m][np.argmax(P[m])]; mb = (f >= 0.05) & (f <= 1.0); Pb = P[mb]; fb = f[mb]
    conc = Pb[np.abs(fb - fpk) <= 0.125].sum() / Pb.sum(); pn = Pb / Pb.sum(); ent = -(pn * np.log(pn + 1e-20)).sum() / np.log(len(pn))
    ph = np.unwrap(np.arctan2(sc[:, 0], sc[:, 1])); t = np.arange(16) * 0.5; slope = np.polyfit(t, ph, 1)[0] / (2 * np.pi) * 60; inst = np.diff(ph) / 0.5 / (2 * np.pi) * 60
    q = np.percentile(s, [25, 75]); return [fpk * 60, slope, inst.std(), np.subtract(*np.percentile(inst, [75, 25])), np.sqrt((s ** 2).mean()), q[1] - q[0], s.max() - s.min(),
                                           sc[:, 0].mean(), sc[:, 1].mean(), (sc[:, 0] < 0).mean(), (np.diff(s) > 0).mean(), conc, ent]
subs = {s: k for k in ("train", "val", "test") for s in sp[k]}; M = {k: [] for k in ("sub", "task", "split", "group", "y", "start", "win", "eeg", "resp", "block")}; BP = []; BF = []; XS = []
for s in sorted(subs):
    for t in TASKS:
        f = f"prepped_clean/{s}_{t}.npz"
        if not os.path.exists(f): continue
        d = np.load(f); e = d["eeg_clean"].astype(bool); r = d["resp_clean"].astype(bool); keep = np.where(e)[0]
        if not len(keep): continue
        x = d["x"][keep]; BP.append(band_feats(x)); rp = d["resp_patch"][keep]; sc = d["phase_sc"][keep]; BF.append(np.array([breath_feats(rp[i], sc[i]) for i in range(len(keep))], np.float32))
        XS.append(x)   # kept for the encoder pass (float16): 18k windows x 64 x 1600 x 2 B ~ 3.7 GB
        n = len(keep); M["sub"] += [s] * n; M["task"] += [t] * n; M["split"] += [subs[s]] * n; M["group"] += [sp["group"][s]] * n; M["y"] += [int(t.startswith("med"))] * n
        M["start"] += d["starts_s"][keep].tolist(); M["win"] += keep.tolist(); M["eeg"] += [True] * n; M["resp"] += r[keep].tolist(); M["block"] += [f"{s}_{t}"] * n
    log("features", s, len(M["sub"]))
M = {k: np.array(v) for k, v in M.items()}; M["both"] = M["eeg"] & M["resp"]; BP = np.concatenate(BP); BF = np.concatenate(BF); N = len(BP)
assert np.isfinite(BP).all(), "non-finite band power"; log("breath features non-finite entries:", int((~np.isfinite(BF)).sum()), "of", BF.size)
cnt = {k: dict(eeg_clean=int((M["split"] == k).sum()), both_clean=int(((M["split"] == k) & M["both"]).sum())) for k in ("train", "val", "test")}; log("counts", cnt)
# phase-convention check: with phase 0 = belt maximum and -180..0 = inhale, the belt must be rising when sin(phi) < 0
chk = float(np.corrcoef(BF[M["both"], 9], BF[M["both"], 10])[0, 1]); log("convention check: corr(inhale fraction from phase sin<0, inhale fraction from belt derivative>0) over both-clean windows =", round(chk, 3), "(positive = convention consistent)")
np.savez_compressed("results/exp23_features.npz", bp=BP, bf=BF, bp_names=np.array(BNAMES), bf_names=np.array(BF_NAMES), **M)
import torch; from universal_brain import load_encoder
dev = torch.device("mps"); enc = load_encoder("small", device="eeg", progress=False).to(dev).eval(); X = np.concatenate(XS); del XS; POS = {}; Z = np.zeros((N, 16, 384), np.float16)
for s in sorted(subs):
    for t in TASKS:
        f = f"prepped_clean/{s}_{t}.npz"
        if os.path.exists(f): POS[f"{s}_{t}"] = np.load(f)["pos"]
with torch.no_grad():
    for i in range(0, N, 16):
        j = np.arange(i, min(i + 16, N)); pos = np.stack([POS[M["block"][k]][M["win"][k]] for k in j])
        tok = enc(x=torch.from_numpy(X[j].astype(np.float32)).to(dev), channel_positions=torch.from_numpy(pos.astype(np.float32)).to(dev)); Z[j] = tok.reshape(len(j), 64, 16, -1).mean(1).float().cpu().numpy().astype(np.float16)
        if (i // 16) % 100 == 0: log("frozen embeddings", i, "/", N)
assert np.isfinite(Z.astype(np.float32)).all(); np.savez_compressed("results/exp23_frozen_ubm_emb.npz", emb=Z, **{k: M[k] for k in ("sub", "task", "split", "start", "win", "block")})
log("done; embedding file", os.path.getsize("results/exp23_frozen_ubm_emb.npz") / 1e6, "MB")
