"""Scalp topomaps for all-64-electrode sinusoid coupling. Reads results/topo_all64_uv_csd_sinusoid_all74.json. Run from ~/fm-finetune/ubm."""
import json, numpy as np, mne
from mne.channels.layout import _find_topomap_coords as _ftc
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
J = json.load(open("results/topo_all64_uv_csd_sinusoid_all74.json")); N = J["n_participants"]; NP = J["n_permutations"]
mont = mne.channels.make_standard_montage("biosemi64"); info = mne.create_info(mont.ch_names, 128.0, "eeg"); info.set_montage(mont)
SPH = (0, 0, 0, 0.095); pos = _ftc(info, picks=list(range(64)), sphere=SPH)
METRICS = ["delta", "theta", "alpha", "beta", "gamma", "theta_beta", "alpha_delta"]
TT = {"delta": "Delta 1–3 Hz", "theta": "Theta 3–7 Hz", "alpha": "Alpha 8–13 Hz", "beta": "Beta 13–30 Hz", "gamma": "Gamma 30–40 Hz", "theta_beta": "Theta/Beta ratio", "alpha_delta": "Alpha/Delta ratio"}
def make(kind, fn):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10.6))
    for k, m in enumerate(METRICS):
        ax = axes.flat[k]; d = J["metrics"][m]
        if kind == "group": v = np.array(d["A_group"]); p = np.array(d["p_group"]); q = np.array(d["q_group"]); lab = "Group sinusoid amplitude A_group\n(log CSD-power units, zero-to-peak; higher =\nstronger phase-consistent coupling)"; cm = "viridis"; vmin, vmax = 0, None
        else: v = np.array(d["mean_z"]); p = np.array(d["p_within_z"]); q = np.array(d["q_within_z"]); lab = "Mean within-participant z_i\n(A_i − own null mean) / own null SD;\nhigher = stronger coupling than chance"; cm = "magma"; vmin, vmax = min(0, v.min()), None
        im, _ = mne.viz.plot_topomap(v, info, axes=ax, sphere=SPH, cmap=cm, vlim=(vmin, vmax if vmax else v.max()), contours=6, sensors=False, outlines="head", show=False, extrapolate="head")
        unc = (p < 0.05) & ~(q < 0.05); fdr = q < 0.05
        ax.scatter(pos[unc, 0], pos[unc, 1], s=55, facecolors="none", edgecolors="w", linewidths=1.4, zorder=6)
        ax.scatter(pos[unc, 0], pos[unc, 1], s=75, facecolors="none", edgecolors="k", linewidths=0.6, zorder=5)
        ax.scatter(pos[fdr, 0], pos[fdr, 1], s=130, marker="*", color="w", edgecolors="k", linewidths=1.0, zorder=7)
        top = np.argsort(p)[:1]; ax.text(0, -0.125, f"{int(fdr.sum())} FDR-sig · {int((p < 0.05).sum())} uncorrected-sig\nmax at {J['channels'][top[0]]} (p = {p[top[0]]:.4f}, q = {q[top[0]]:.3f})", ha="center", va="top", fontsize=9)
        ax.set_title(TT[m], fontsize=13, pad=8); cb = fig.colorbar(im, ax=ax, shrink=0.72, pad=0.02); cb.set_label(lab, fontsize=8.5); cb.ax.tick_params(labelsize=8)
    ka = axes.flat[7]; ka.set_axis_off(); ka.text(0.0, 0.5, ("Key\n\n★ filled white star: survives Benjamini–Hochberg\n   FDR q < 0.05 across the 64 electrodes\n   (separately for each index)\n\n◯ open circle: uncorrected p < 0.05 only\n   (not FDR-significant)\n\n"
        f"p-values: {NP:,} block-level circular shifts of the\nrespiratory phase (same shift for all electrodes),\none-sided (statistic ≥ observed).\n\nTop of head = front (nose up). True-unit surface Laplacian (CSD, V/m²,\nspherical spline) of the average-referenced,\nICA-cleaned 1–40 Hz EEG in volts (no per-channel scaling), 128 Hz, 1-s windows every 0.1 s.\nUnbinned sinusoid: y = b0 + c·cos φ + s·sin φ.\n\nThe seven indices and 64 electrodes are tested\nseparately; only within-index FDR is applied."), transform=ka.transAxes, va="center", fontsize=10.2, linespacing=1.25)
    ttl = "Group phase-consistent respiratory sinusoid amplitude (A_group)" if kind == "group" else "Within-participant respiratory sinusoid coupling (mean null-normalised z_i)"
    fig.suptitle(f"{ttl} at all 64 electrodes after true-unit surface Laplacian (CSD, V/m²) — all ds003969 participants with a Resp channel, all blocks (n = {N}); 128 Hz, 0.1-s step", fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(fn, dpi=150, bbox_inches="tight"); plt.close(fig)
make("group", "figs/topo_all64_uv_csd_group_sinusoid_all74.png"); make("within", "figs/topo_all64_uv_csd_within_sinusoid_all74.png"); print("saved")
