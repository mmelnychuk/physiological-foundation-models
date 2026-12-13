"""Experiment 3, Stage 2b part 1: longer-span breathing features (strictly within each block).  Run from ~/fm-finetune/ubm.
Spans are built from runs of CONSECUTIVE resp_clean 8-s windows within one block (windows are contiguous, stride 8 s, so concatenating resp_patch of consecutive windows gives the continuous 16 Hz belt).
  p32 / p64 ("pooled", block-stride): non-overlapping chunks of 4 / 8 resp_clean windows of the block in time order, gaps allowed; PSD averaged over the contiguous pieces, phase/interval measures computed within pieces only.
  s32: non-overlapping 4-window (32-s) chunks of each run; s64: non-overlapping 8-window (64-s) chunks; full: every resp_clean window of the block (all runs).  Leftover windows shorter than a chunk are dropped.
Breathing does not need clean EEG, so spans use resp_clean (belt quality) only; block- and participant-level comparisons are restricted to the 43 test blocks that have >=1 eeg_clean & resp_clean window.
Writes results/exp23_breath_spans.npz."""
import json, os, numpy as np
sp = json.load(open("splits/all70_stratified_split.json")); TASKS = ["med1breath", "med2", "think1", "think2"]; subs = {s: k for k in ("train", "val", "test") for s in sp[k]}
NAMES = ["rate_psd_bpm", "rate_phase_bpm", "ibi_mean_s", "ibi_sd_s", "ibi_cv", "instfreq_sd_bpm", "instfreq_iqr_bpm", "spec_concentration", "spec_entropy", "amp_iqr_z", "amp_rms_z", "breath_amp_mean_z", "breath_amp_cv", "inhale_duty"]
FS = 16.0; NF = 4096; f = np.fft.rfftfreq(NF, 1 / FS)
def feats(segs):
    """segs: list of (belt (L,), phase angles (P,) at 2 Hz patch rate) for contiguous pieces of one span"""
    Pt = np.zeros(len(f)); tot = 0; adv = 0.0; dur = 0.0; inst = []; ibi = []; amps = []; duty = []; allb = []
    for s, ph in segs:
        sd = s - s.mean(); Pt += np.abs(np.fft.rfft(sd * np.hanning(len(s)), NF)) ** 2; tot += len(s); allb.append(s)
        u = np.unwrap(ph); t = np.arange(len(u)) * 0.5; adv += u[-1] - u[0]; dur += t[-1]; inst += list(np.diff(u) / 0.5 / (2 * np.pi) * 60)
        # breath events from the phase: peak (belt max) where unwrapped phase crosses 2*pi*k; trough where it crosses 2*pi*k - pi
        def cross(off):
            ks = np.arange(np.ceil((u[0] - off) / (2 * np.pi)), np.floor((u[-1] - off) / (2 * np.pi)) + 1); return np.interp(ks * 2 * np.pi + off, u, t) if np.all(np.diff(u) > 0) else np.array([np.interp(k * 2 * np.pi + off, np.maximum.accumulate(u), t) for k in ks])
        pk = cross(0.0); tr = cross(-np.pi); ibi += list(np.diff(pk))
        for a, b in zip(pk[1:], pk[:-1]):
            tt = tr[(tr > b) & (tr < a)]
            if len(tt): duty.append((a - tt[-1]) / (a - b)); amps.append(s[min(int(round(a * FS)), len(s) - 1)] - s[min(int(round(tt[-1] * FS)), len(s) - 1)])
    m = (f >= 0.05) & (f <= 0.6); fpk = f[m][np.argmax(Pt[m])]; mb = (f >= 0.05) & (f <= 1.0); Pb = Pt[mb]; fb = f[mb]
    conc = Pb[np.abs(fb - fpk) <= 0.05].sum() / Pb.sum(); pn = Pb / Pb.sum(); ent = -(pn * np.log(pn + 1e-20)).sum() / np.log(len(pn)); b = np.concatenate(allb); q = np.percentile(b, [25, 75]); inst = np.array(inst)
    ibi = np.array(ibi); amps = np.array(amps); nan = float("nan")
    return [fpk * 60, adv / dur / (2 * np.pi) * 60 if dur > 0 else nan, ibi.mean() if len(ibi) >= 2 else nan, ibi.std() if len(ibi) >= 2 else nan, ibi.std() / ibi.mean() if len(ibi) >= 2 else nan,
            inst.std(), np.subtract(*np.percentile(inst, [75, 25])), conc, ent, q[1] - q[0], np.sqrt((b ** 2).mean()), amps.mean() if len(amps) else nan, amps.std() / amps.mean() if len(amps) >= 2 and amps.mean() > 0 else nan, np.mean(duty) if duty else nan], len(ibi) + 1
OUT = {k: dict(F=[], sub=[], task=[], block=[], split=[], y=[], nwin=[], nbreaths=[], start=[]) for k in ("s32", "s64", "p32", "p64", "full")}; BLK = {}
for s in sorted(subs):
    for t in TASKS:
        fn = f"prepped_clean/{s}_{t}.npz"
        if not os.path.exists(fn): continue
        d = np.load(fn); r = d["resp_clean"].astype(bool); e = d["eeg_clean"].astype(bool); st = d["starts_s"]; rp = d["resp_patch"]; ang = np.arctan2(d["phase_sc"][..., 0], d["phase_sc"][..., 1]); b = f"{s}_{t}"
        BLK[b] = dict(n_windows=int(len(r)), n_resp_clean=int(r.sum()), n_both=int((r & e).sum()))
        runs = []; cur = []
        for i in range(len(r)):
            if r[i] and (not cur or abs(st[i] - st[cur[-1]] - 8) < 1e-3): cur.append(i)
            else:
                if cur: runs.append(cur)
                cur = [i] if r[i] else []
        if cur: runs.append(cur)
        seg = lambda idx: (rp[idx].reshape(-1), ang[idx].reshape(-1))
        def add(kind, segs, nwin, start):
            v, nb = feats(segs); o = OUT[kind]; o["F"].append(v); o["sub"].append(s); o["task"].append(t); o["block"].append(b); o["split"].append(subs[s]); o["y"].append(int(t.startswith("med"))); o["nwin"].append(nwin); o["nbreaths"].append(nb); o["start"].append(start)
        for kind, L in (("s32", 4), ("s64", 8)):
            for run in runs:
                for c in range(len(run) // L): idx = run[c * L:(c + 1) * L]; add(kind, [seg(idx)], L, float(st[idx[0]]))
        rc = np.where(r)[0]   # pooled spans: chunks of 4 / 8 resp_clean windows in time order (gaps allowed); features use each contiguous piece separately
        for kind, L in (("p32", 4), ("p64", 8)):
            for c in range(len(rc) // L):
                idx = rc[c * L:(c + 1) * L]; pieces = np.split(idx, np.where(np.diff(st[idx]) > 8.001)[0] + 1); add(kind, [seg(list(p)) for p in pieces], L, float(st[idx[0]]))
        if runs: add("full", [seg(run) for run in runs], int(r.sum()), float(st[runs[0][0]]))
save = {}
for k, o in OUT.items():
    Fk = np.array(o["F"], np.float32); save[f"{k}_F"] = Fk
    for a in ("sub", "task", "block", "split", "y", "nwin", "nbreaths", "start"): save[f"{k}_{a}"] = np.array(o[a])
    print(k, "spans", {sp_: int((np.array(o["split"]) == sp_).sum()) for sp_ in ("train", "val", "test")}, "NaN entries", int(np.isnan(Fk).sum()), "median breaths/span", float(np.median(o["nbreaths"])))
np.savez_compressed("results/exp23_breath_spans.npz", names=np.array(NAMES), blocks_json=json.dumps(BLK), **save)
