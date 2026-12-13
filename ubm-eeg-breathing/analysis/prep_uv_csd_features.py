"""True physical-unit (volts) surface-Laplacian (CSD) feature extraction for ds003969, via the EXACT cleaning pipeline of prep_ds003969_clean.py.
prep_ds003969_clean.prep_block_clean is called unchanged; instead of the Universal Brain Model processor we pass a stand-in `proc` that receives the cleaned, bad-channel-interpolated
Raw (64 EEG channels, VOLTS, 256 Hz, 1-40 Hz, average-referenced, ICA-cleaned, NO per-channel scaling) and
  (1) checks units, (2) rf_csd = mne.preprocessing.compute_current_source_density(rf)  (returns a COPY; V/m^2),
  (3) for every clean run (runs of consecutive 8-s windows with eeg_clean & resp_clean taken from the EXISTING prepped_clean/*.npz masks) resamples 256 -> 128 Hz and computes the
      identical 1-s Hann / 0.1-s step log band-power features as topo_all64_sinusoid_all74.py, for BOTH the average-referenced signal (control, same signal path) and the CSD signal.
Outputs go to csd_uv_features/{sub}_{task}.npz (+ meta json).  prepped_clean/ is only READ."""
import json, os, sys, numpy as np, mne, scipy.signal as ss
FS = 128; NC = 64; METRICS = ["delta", "theta", "alpha", "beta", "gamma", "theta_beta", "alpha_delta"]; NM = 7
BANDS = {"delta": (1, 3), "theta": (3, 7), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}
W = ss.get_window("hann", FS); FR = np.fft.rfftfreq(FS, 1 / FS); BM = {k: (FR >= a) & (FR <= b) for k, (a, b) in BANDS.items()}
def runs_of(d):
    ok = d["eeg_clean"].astype(bool) & d["resp_clean"].astype(bool); st = d["starts_s"]; n = len(st); i = 0
    while i < n:
        if not ok[i]: i += 1; continue
        j = i
        while j + 1 < n and ok[j + 1] and abs(st[j + 1] - st[j] - 8) < 1e-3: j += 1
        yield i, j; i = j + 1
def run_series(sig, tc):
    s0 = np.round((tc - 0.5) * FS).astype(int); out = np.zeros((len(tc), NM * NC))
    for a in range(0, len(tc), 800):
        idx = s0[a:a + 800, None] + np.arange(FS)[None, :]; seg = sig[:, idx]; seg = (seg - seg.mean(-1, keepdims=True)) * W
        P = np.abs(np.fft.rfft(seg, axis=-1)) ** 2; lp = {k: np.log(P[:, :, m].mean(-1)) for k, m in BM.items()}
        lp["theta_beta"] = lp["theta"] - lp["beta"]; lp["alpha_delta"] = lp["alpha"] - lp["delta"]
        for mi, m in enumerate(METRICS): out[a:a + 800, mi * NC:(mi + 1) * NC] = lp[m].T
    return out
class _T:
    def __init__(self, a): self.a = a; self.shape = a.shape
    def numpy(self): return self.a
def make_proc(sub, task, ref_dir, feat_dir):
    def proc(rf, starts, duration):
        d = np.load(f"{ref_dir}/{sub}_{task}.npz"); n = len(starts)
        ref_starts = d["starts_s"]; assert len(ref_starts) == n and np.allclose(ref_starts, np.array(starts), atol=1e-3), "window starts differ from prepped_clean"
        fs = rf.info["sfreq"]; assert abs(fs - 256.0) < 1e-9
        data = rf.get_data(picks="eeg"); chn = [rf.ch_names[i] for i in mne.pick_types(rf.info, eeg=True)]
        csd_raw = mne.preprocessing.compute_current_source_density(rf, verbose=False)           # copy
        csd = csd_raw.get_data()
        chk = dict(rf_units="V" , rf_sd_per_channel_V_median=float(np.median(data.std(1))), rf_sd_per_channel_V_min=float(data.std(1).min()), rf_sd_per_channel_V_max=float(data.std(1).max()),
                   csd_sd_per_channel_median=float(np.median(csd.std(1))), csd_coil_type_is_CSD=bool(csd_raw.info["chs"][0]["coil_type"] == mne.io.constants.FIFF.FIFFV_COIL_EEG_CSD),
                   csd_unit_is_V_per_m2=bool(csd_raw.info["chs"][0]["unit"] == mne.io.constants.FIFF.FIFF_UNIT_V_M2), rf_unit_is_V=bool(rf.info["chs"][0]["unit"] == mne.io.constants.FIFF.FIFF_UNIT_V),
                   rf_not_modified=bool(np.array_equal(rf.get_data(picks="eeg"), data)), csd_equals_rf=bool(np.allclose(csd, data)),
                   median_abs_corr_csd_vs_ar=float(np.median([abs(np.corrcoef(csd[i], data[i])[0, 1]) for i in range(NC)])), ch_order_ok=bool(chn == mne.channels.make_standard_montage("biosemi64").ch_names),
                   eeg_rows_equal_dataset=bool(rf.info["custom_ref_applied"] != mne.io.constants.FIFF.FIFFV_MNE_CUSTOM_REF_CSD))
        out = {}; nrow = 0; runs = []
        for i, j in runs_of(d):
            a = int(round(starts[i] * fs)); b = a + (j - i + 1) * int(8 * fs)
            tc = np.arange(0.5, ((j - i + 1) * 8 * FS) / FS - 0.5 + 1e-9, 0.1)
            if len(tc) < 20: continue
            for nm, S in (("ar", data), ("csd", csd)):
                sig = ss.resample_poly(S[:, a:b], 1, 2, axis=1); out[f"{nm}_{i}_{j}"] = run_series(sig, tc).astype(np.float32)
            nrow += len(tc); runs.append([int(i), int(j), int(len(tc))])
        np.savez(f"{feat_dir}/{sub}_{task}.npz", **out); chk.update(sub=sub, task=task, runs=runs, rows=nrow, n_windows=int(n))
        json.dump(chk, open(f"{feat_dir}/meta/{sub}_{task}.json", "w"), indent=1)
        return {"x": _T(np.zeros((n, 64, 1), np.float32)), "channel_positions": _T(np.zeros((n, 64, 3), np.float32))}
    return proc
