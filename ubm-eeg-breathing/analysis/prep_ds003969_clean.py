"""Clean preprocessing of one ds003969 block, following Melnychuk, Robertson, Plini & Dockree (2021, Brain Sciences 11(10):1324) EEG cleaning
(notch, 1-100 Hz extended-Infomax ICA labelled with ICLabel, applied to 1-40 Hz EEG) as approved by Michael on 12 Dec 2026, plus BioSemi referencing.

EEG (all on numpy arrays in microvolts, scalp = 64 BioSemi channels, raw is CMS-relative):
 1 read .bdf (1024 or 2048 Hz), pick 64 scalp channels + Resp, subtract per-channel median (DC)
 2 notch 50, 100, 150 Hz (those below Nyquist; FIR) then anti-aliased resample to 256 Hz
 3 bad channels BEFORE referencing, on a 1 Hz high-passed copy: Fp1 (always), flat (SD < 0.5 uV or < 10% of the median SD), median 5-s correlation with the median of its 6 nearest neighbours (1-40 Hz) < 0.4
 4 global average reference over the GOOD channels only
 5 pre-ICA masking of 1-s segments (good channels, 1-40 Hz): flagged if >= 10% of channels have peak-to-peak > 200 uV, or the channel-median RMS exceeds
   median + 5 x MAD of that quantity; flagged segments become BAD_movement annotations (ICA fitted with reject_by_annotation=True)
 6 extended Infomax ICA (n_components = n_good - 1, seed 97) on the 1-100 Hz copy, ICLabel (mne-icalabel); reject components whose top class is
   eye blink / muscle artifact / heart beat / line noise / channel noise with p >= 0.7 (brain and other kept)
 7 ICA unmixing applied to the 1-40 Hz, average-referenced good channels
 8 bad channels interpolated (spherical spline) after ICA
 9 Universal Brain Model processor ("small": 0.1-75 Hz, 50/60 Hz notch, 200 Hz, robust scaling, clamp +-20), 8-s windows, stride 8 s, first/last 16 s trimmed
10 eeg_clean per window = no overlap with any BAD_movement segment
Resp: 16 Hz (anti-aliased) -> 0.05 Hz zero-phase Butterworth high-pass (order 2) -> Savitzky-Golay (31 samples = 1.94 s, order 3) -> z-score per block -> Hilbert phase
 (phase 0 = belt maximum, polarity unverified) -> per 0.5-s patch circular-mean (sin, cos) and resultant length R, plus per-window quality flags
 resp_slip_frac, resp_peak_to_median (0.05-0.6 Hz), resp_patch_R, resp_clean = (slip<0.05)&(ptm>=6)&(R>=0.95).
"""
import argparse, json, os, subprocess, time, warnings
import numpy as np, scipy.signal as ss, mne
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
S3 = "https://s3.amazonaws.com/openneuro.org/ds003969"
MONT = mne.channels.make_standard_montage("biosemi64"); B64 = list(MONT.ch_names)
_pos = np.array([MONT.get_positions()["ch_pos"][n] for n in B64]); _D = np.linalg.norm(_pos[:, None] - _pos[None], axis=-1); NEIGH = [list(np.argsort(_D[i])[1:7]) for i in range(64)]
FS_EEG = 256; WIN_S = 8.0; PATCH_S = 0.5; RESP_FS = 16.0; TRIM = 16.0; STRIDE = 8.0
CLEAN_SLIP, CLEAN_PTM, CLEAN_R = 0.05, 6.0, 0.95
P2P_UV, P2P_FRAC, MAD_K, ICA_P = 200.0, 0.10, 5.0, 0.7
ARTEFACT = ["eye blink", "muscle artifact", "heart beat", "line noise", "channel noise"]; BANDS = {"1-4": (1, 4), "4-8": (4, 8), "8-13": (8, 13), "13-30": (13, 30), "30-40": (30, 40)}

def download(sub, task, data_dir):
    fn = f"{sub}_task-{task}_eeg.bdf"; path = os.path.join(data_dir, fn)
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True); subprocess.run(["curl", "-s", "-f", "-o", path, f"{S3}/{sub}/eeg/{fn}"], check=True)
    return path
def bp(x, fs, lo, hi): return ss.sosfiltfilt(ss.butter(4, [lo, hi], "bp", fs=fs, output="sos"), x, axis=-1)
def find_bad_channels(x, fs):
    sd = ss.sosfiltfilt(ss.butter(4, 1.0, "hp", fs=fs, output="sos"), x, axis=-1).std(1); med = np.median(sd)
    flat = [B64[i] for i in range(64) if sd[i] < 0.5 or sd[i] < 0.1 * med]
    u = bp(x, fs, 1.0, 40.0); w = int(5 * fs); nw = x.shape[1] // w; corr = np.zeros((64, nw))
    for k in range(nw):
        seg = u[:, k * w:(k + 1) * w]
        for i in range(64): corr[i, k] = np.corrcoef(seg[i], np.median(seg[NEIGH[i]], 0))[0, 1] if seg[i].std() > 1e-6 else 0.0
    mc = np.median(corr, 1); lowc = [B64[i] for i in range(64) if mc[i] < 0.4]
    return sorted(set(flat) | set(lowc) | {"Fp1"}), flat, lowc, {B64[i]: round(float(mc[i]), 2) for i in range(64) if mc[i] < 0.6}
def find_bad_segments(xg, fs):
    u = bp(xg, fs, 1.0, 40.0); n = u.shape[1] // int(fs); s = int(fs); seg = u[:, :n * s].reshape(len(u), n, s)
    p2p = seg.max(-1) - seg.min(-1); frac = (p2p > P2P_UV).mean(0); rms = np.median(np.sqrt((seg ** 2).mean(-1)), 0); med = np.median(rms); mad = np.median(np.abs(rms - med))
    bad = (frac >= P2P_FRAC) | (rms - med > MAD_K * mad); return bad, dict(median_channel_rms_uV=float(med), mad_uV=float(mad), n_p2p_flagged=int((frac >= P2P_FRAC).sum()), n_rms_flagged=int((rms - med > MAD_K * mad).sum()))
def resp_pipeline(resp, fs):
    q = int(round(fs / RESP_FS)); assert abs(fs / RESP_FS - q) < 1e-6 and q in (64, 128), f"unexpected fs {fs}"
    x = resp
    for f in ([8, 8] if q == 64 else [8, 8, 2]): x = ss.decimate(x, f, zero_phase=True)
    x = ss.sosfiltfilt(ss.butter(2, 0.05, "hp", fs=RESP_FS, output="sos"), x); x = ss.savgol_filter(x, 31, 3); x = (x - x.mean()) / x.std()
    an = ss.hilbert(x); ph = np.angle(an); env = np.abs(an); inst = np.diff(np.unwrap(ph)) * RESP_FS / (2 * np.pi); inst = np.r_[inst, inst[-1]]
    return x, ph, env, inst

def prep_block_clean(sub, task, out_dir, bdf_path, proc, keep_bdf=False, seed=97):
    from mne_icalabel.iclabel import iclabel_label_components
    from mne_icalabel.config import ICLABEL_NUMERICAL_TO_STRING
    CL = [ICLABEL_NUMERICAL_TO_STRING[i] for i in range(7)]; os.makedirs(out_dir, exist_ok=True); t0 = time.time(); meta = dict(sub=sub, task=task, pipeline="prep_ds003969_clean (Melnychuk 2021-style + ICLabel p>=0.7)")
    try:
        raw = mne.io.read_raw_bdf(bdf_path, preload=True); fs = raw.info["sfreq"]; has_resp = "Resp" in raw.ch_names; dur = float(raw.times[-1] + 1 / fs)
        sc = np.stack([raw.get_data(picks=[n])[0] for n in B64]) * 1e6; resp = raw.get_data(picks=["Resp"])[0] if has_resp else None; del raw
        meta.update(fs=fs, dur_s=dur, has_resp=has_resp); sc -= np.median(sc, 1, keepdims=True)
        notch = [f for f in (50, 100, 150) if f < fs / 2]; sc = mne.filter.notch_filter(sc, fs, freqs=notch, method="fir", notch_widths=2.0, verbose=False)
        x = mne.filter.resample(sc, up=FS_EEG, down=fs, axis=-1); del sc; T = x.shape[1]; meta["notch_hz"] = notch
        bads, flat, lowc, mcorr = find_bad_channels(x, FS_EEG); good = [i for i in range(64) if B64[i] not in bads]; gn = [B64[i] for i in good]
        meta.update(bad_channels=bads, flat_channels=flat, low_corr_channels=lowc, low_neighbour_corr=mcorr, n_good=len(good))
        xr = x - x[good].mean(0)                                           # global average reference over good channels
        badseg, segstat = find_bad_segments(xr[good], FS_EEG); nseg = len(badseg); meta.update(n_segments_1s=int(nseg), n_bad_segments=int(badseg.sum()), masked_movement_frac=float(badseg.mean()), segment_stats=segstat)
        info = mne.create_info(gn, FS_EEG, "eeg")
        def mk(arr_uv, annot=False):
            r = mne.io.RawArray(arr_uv * 1e-6, info.copy(), verbose=False); r.set_montage(MONT)
            if annot and badseg.any():
                on = np.where(badseg)[0].astype(float); r.set_annotations(mne.Annotations(on, np.ones(len(on)), "BAD_movement"))
            return r
        ria = mk(mne.filter.filter_data(xr[good], FS_EEG, 1.0, 100.0, method="fir", verbose=False), annot=True)
        ncomp = len(good) - 1; ica = mne.preprocessing.ICA(n_components=ncomp, method="infomax", fit_params=dict(extended=True), max_iter=500, random_state=seed)
        t1 = time.time(); ica.fit(ria, reject_by_annotation=True); fit_s = time.time() - t1
        kept = ria.get_data(reject_by_annotation="omit"); rlab = mne.io.RawArray(kept, info.copy(), verbose=False); rlab.set_montage(MONT)   # unmasked data only, for the labelling
        prob = iclabel_label_components(rlab, ica, inplace=False); lab = [CL[i] for i in prob.argmax(1)]; pm = prob.max(1)
        rej = [i for i in range(ncomp) if lab[i] in ARTEFACT and pm[i] >= ICA_P]
        meta["ica"] = dict(n_components=ncomp, fit_seconds=round(fit_s, 1), n_iter=int(ica.n_iter_), data_seconds_used_for_fit=round(kept.shape[1] / FS_EEG, 1), counts_argmax={c: lab.count(c) for c in CL}, n_rejected=len(rej),
                           rejected_by_class={c: sum(1 for i in rej if lab[i] == c) for c in ARTEFACT}, rejected=[dict(ic=i, label=lab[i], p=round(float(pm[i]), 3)) for i in rej],
                           artefact_argmax_below_threshold=[dict(ic=i, label=lab[i], p=round(float(pm[i]), 3)) for i in range(ncomp) if lab[i] in ARTEFACT and pm[i] < ICA_P],
                           all_components=[dict(ic=i, label=lab[i], p=round(float(pm[i]), 3)) for i in range(ncomp)])
        ana = mk(bp(xr[good], FS_EEG, 1.0, 40.0)); ica.exclude = rej; rc = ana.copy(); ica.apply(rc)
        a_uv = ana.get_data() * 1e6; c_uv = rc.get_data() * 1e6; keepmask = np.ones(T, bool)
        for k in np.where(badseg)[0]: keepmask[k * FS_EEG:(k + 1) * FS_EEG] = False
        keepmask[nseg * FS_EEG:] = True if nseg * FS_EEG < T else keepmask[nseg * FS_EEG:]
        rv = {}
        for nm, m in (("all", np.ones(T, bool)), ("unmasked", keepmask)):
            rv[f"total_removed_frac_{nm}"] = round(float(((a_uv - c_uv)[:, m]).var() / a_uv[:, m].var()), 4)
            for b, (lo, hi) in BANDS.items():
                sos = ss.butter(4, [lo, hi], "bp", fs=FS_EEG, output="sos"); fa = ss.sosfiltfilt(sos, a_uv, axis=-1)[:, m]; fc = ss.sosfiltfilt(sos, c_uv, axis=-1)[:, m]
                rv[f"removed_frac_{b}Hz_{nm}"] = round(float(1 - fc.var() / fa.var()), 4)
        meta["variance_removed_by_ICA"] = rv
        full = np.zeros((64, T)); full[good] = c_uv; fi = mne.create_info(B64, FS_EEG, "eeg"); rf = mne.io.RawArray(full * 1e-6, fi, verbose=False); rf.set_montage(MONT); rf.info["bads"] = list(bads); rf.interpolate_bads(reset_bads=True)
        starts = np.arange(TRIM, dur - TRIM - WIN_S + 1e-6, STRIDE); inp = proc(rf, starts=[float(s) for s in starts], duration=WIN_S); xw = inp["x"]; pos = inp["channel_positions"]; n = len(starts)
        xn = xw.numpy(); meta.update(n_windows=int(n), x_shape=list(xw.shape), x_finite=bool(np.isfinite(xn).all()), x_absmax=float(np.abs(xn).max()), x_sd=float(xn.std()), x_frac_clamped=float((np.abs(xn) >= 19.99).mean()))
        eeg_clean = np.array([not badseg[int(np.floor(s)):int(np.ceil(s + WIN_S))].any() for s in starts]); meta["eeg_clean_frac"] = float(eeg_clean.mean()); meta["n_eeg_clean"] = int(eeg_clean.sum())
        out = dict(x=xn.astype(np.float16), pos=pos.numpy().astype(np.float32), starts_s=starts.astype(np.float32), eeg_clean=eeg_clean)
        if has_resp:
            xs, ph, env, inst = resp_pipeline(np.nan_to_num(resp), fs); P = int(WIN_S / PATCH_S); ppl = int(PATCH_S * RESP_FS)
            qs = np.zeros(n, np.float32); qp = np.zeros(n, np.float32); sc_ = np.zeros((n, P, 2), np.float32); R = np.zeros((n, P), np.float32); rp = np.zeros((n, P, ppl), np.float32); ft = np.zeros((n, 3), np.float32)
            for k, s in enumerate(starts):
                a = int(round(s * RESP_FS)); b = a + int(WIN_S * RESP_FS); z = np.exp(1j * ph[a:b]).reshape(P, ppl).mean(1); R[k] = np.abs(z); zz = z / np.maximum(np.abs(z), 1e-9); sc_[k, :, 0] = zz.imag; sc_[k, :, 1] = zz.real
                rp[k] = xs[a:b].reshape(P, ppl); ft[k] = [60 * inst[a:b].mean(), 60 * inst[a:b].std(), env[a:b].mean()]; qs[k] = (inst[a:b] < 0).mean()
                w = xs[a:b] - xs[a:b].mean(); nf = 8 * len(w); fr = np.fft.rfftfreq(nf, 1 / RESP_FS); pw = np.abs(np.fft.rfft(w, n=nf)) ** 2; mb = (fr >= 0.05) & (fr <= 0.6); qp[k] = pw[mb].max() / max(np.median(pw[mb]), 1e-30)
            qR = R.mean(1).astype(np.float32); rclean = (qs < CLEAN_SLIP) & (qp >= CLEAN_PTM) & (qR >= CLEAN_R)
            out.update(phase_sc=sc_, phase_R=R, resp_patch=rp, resp_feat=ft, resp_slip_frac=qs, resp_peak_to_median=qp.astype(np.float32), resp_patch_R=qR, resp_clean=rclean)
            meta.update(resp_clean_frac=float(rclean.mean()), n_resp_clean=int(rclean.sum()), n_both_clean=int((rclean & eeg_clean).sum()), median_rate_bpm=float(np.median(60 * inst[int(TRIM * RESP_FS):-int(TRIM * RESP_FS)])),
                        resp_clean_thresholds=dict(slip_lt=CLEAN_SLIP, peak_to_median_ge=CLEAN_PTM, patch_R_ge=CLEAN_R))
        np.savez_compressed(os.path.join(out_dir, f"{sub}_{task}.npz"), **out); meta["seconds"] = round(time.time() - t0, 1)
        json.dump(meta, open(os.path.join(out_dir, f"{sub}_{task}.json"), "w"), indent=1); return meta
    finally:
        if not keep_bdf and os.path.exists(bdf_path): os.remove(bdf_path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--sub", required=True); ap.add_argument("--blocks", nargs="+", default=["med1breath", "think1"])
    ap.add_argument("--out", default="prepped_clean"); ap.add_argument("--data-dir", default="tmp_bdf_clean"); ap.add_argument("--keep-bdf", action="store_true"); a = ap.parse_args()
    from universal_brain import load_processor; proc = load_processor("small", device="eeg")
    for t in a.blocks:
        m = prep_block_clean(a.sub, t, a.out, download(a.sub, t, a.data_dir), proc, a.keep_bdf)
        print(a.sub, t, "windows", m["n_windows"], "eeg_clean", m["n_eeg_clean"], "resp_clean", m.get("n_resp_clean"), "both", m.get("n_both_clean"), "bads", m["bad_channels"], "masked", round(m["masked_movement_frac"], 3), "ICA rejected", m["ica"]["n_rejected"], m["ica"]["rejected_by_class"])
