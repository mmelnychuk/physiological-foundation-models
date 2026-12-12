"""Shared preprocessing and windowing for the Kluger et al. (2024) Chronos-2 forecasting experiment.
Third-party data stay in data/kluger/ (gitignored). Only participant IDs go into splits/kluger_split.json."""
import glob, json, os
import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfilt, sosfilt_zi

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FS_RAW, FS = 600, 16
F_LO, F_HI, ORDER = 0.1, 1.0, 2        # causal Butterworth band-pass (order 2 prototype -> 4 poles)
TRIM_S = 20                             # drop the first 20 s: filter start-up transient
CONTEXT, HORIZON, STRIDE = 512, 48, 32  # 32 s of context, 3 s ahead (48 steps at 16 Hz), a test window every 2 s
SPLIT_FILE = os.path.join(HERE, "splits", "kluger_split.json")
CACHE = os.path.join(HERE, "data", "kluger", "derived", "series16.npz")   # inside gitignored data/kluger/


def causal_bandpass(x, fs=FS_RAW, f_lo=F_LO, f_hi=F_HI, order=ORDER):
    """Causal band-pass: forward-only sosfilt, steady-state init on x[0]."""
    sos = butter(order, [f_lo, f_hi], btype="bandpass", fs=fs, output="sos")
    y, _ = sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])
    return y


def boxcar_to_16hz(x):
    """Exact mean over consecutive 62.5 ms intervals (37.5 raw samples; not an integer, so interval edges are
    handled by linear interpolation of the running sum). Each output sample uses only raw samples up to its
    own end time (causal)."""
    n = len(x); k = FS_RAW / FS
    c = np.r_[0.0, np.cumsum(x)]                       # c[i] = sum of x[:i]
    m = int(n // k)
    edges = np.arange(m + 1) * k
    C = np.interp(edges, np.arange(n + 1), c)
    return ((C[1:] - C[:-1]) / k)


def load_raw(path):
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["data"]
    lab = list(d.label); T = np.asarray(d.trial)
    g = lambda nme: T[lab.index(nme)].astype(float)
    assert d.fsample == FS_RAW
    return g("eyepupil"), g("eyepupil_int"), g("respir")


def build_cache():
    files = sorted(glob.glob(os.path.join(HERE, "data/kluger/preproc/A*.mat")))
    out, info = {}, {}
    for f in files:
        sid = os.path.basename(f)[1:5]
        raw, pint, res = load_raw(f)
        interp = (pint != raw).astype(float)           # samples the authors replaced
        p = boxcar_to_16hz(causal_bandpass(pint)); r = boxcar_to_16hz(causal_bandpass(res))
        im = boxcar_to_16hz(interp) > 0                  # any interpolated raw sample inside the 62.5 ms block
        t0 = TRIM_S * FS
        p, r, im = p[t0:], r[t0:], im[t0:]
        sp, sr = p.std(), r.std()                        # per-participant scale (whole usable recording)
        s60p, s60r = p[:60 * FS].std(), r[:60 * FS].std()  # for the leakage check: first 60 s only
        out[sid] = dict(p=(p - p.mean()) / sp, r=(r - r.mean()) / sr, im=im)
        info[sid] = dict(n16=len(p), sd_p=sp, sd_r=sr, sd60_p=s60p, sd60_r=s60r, pct_interp=100 * im.mean())
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, **{f"{s}_{k}": v for s, d in out.items() for k, v in d.items()})
    json.dump(info, open(os.path.join(os.path.dirname(CACHE), "series16_info.json"), "w"), indent=1)
    return out, info


def load_cache():
    z = np.load(CACHE)
    ids = sorted({k.split("_")[0] for k in z.files})
    return {s: dict(p=z[f"{s}_p"], r=z[f"{s}_r"], im=z[f"{s}_im"]) for s in ids}


def make_split(ids, seed=20261211):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(sorted(ids))
    sp = dict(seed=seed, rule="numpy default_rng(seed).permutation(sorted participant IDs); first 40 train, next 8 validation, last 8 test",
              train=sorted(perm[:40].tolist()), validation=sorted(perm[40:48].tolist()), test=sorted(perm[48:].tolist()))
    os.makedirs(os.path.dirname(SPLIT_FILE), exist_ok=True)
    json.dump(sp, open(SPLIT_FILE, "w"), indent=1)
    return sp


def windows(S, sid, stride=STRIDE):
    """Forecast windows for one participant: context = previous 512 samples, target = next 48. Returns start indices."""
    n = len(S[sid]["p"])
    return np.arange(CONTEXT, n - HORIZON + 1, stride)
