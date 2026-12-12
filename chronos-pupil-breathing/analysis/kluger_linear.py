#!/usr/bin/env python3
"""Linear ridge baselines on the same split/windows as the Chronos-2 experiment (Kluger et al. 2024, resting data).
Features: the last 512 samples (32 s at 16 Hz) of pupil and/or breathing (lagged values); target: the next 48 samples (3 s) of pupil.
Multi-output ridge (closed form, centred, no penalty on the intercept). Ridge alpha chosen on the 8 validation people only;
the chosen model is then scored once on the 8 test people. Training windows: all 40 training people, every 4th start (stride 4).
Conditions: pupil only, breathing only, pupil + breathing, pupil + circularly shifted breathing (control: shifted by a third of the recording)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kluger_common as K

RES = os.path.join(K.HERE, "results")
ALPHAS = 10.0 ** np.arange(-6, 9)     # grid on the raw feature scale (features are z-scored, 512 lags each)
KINDS = {"pupil only": ("p",), "breathing only": ("r",), "pupil + breathing": ("p", "r"), "pupil + shifted breathing": ("p", "rs")}


def series(S, sid):
    r = S[sid]["r"]
    return dict(p=S[sid]["p"], r=r, rs=np.roll(r, len(r) // 3))


def feats(S, sid, starts, chans):
    D = series(S, sid); idx = starts[:, None] + np.arange(-K.CONTEXT, 0)[None, :]
    return np.concatenate([D[c][idx] for c in chans], axis=1)


def targets(S, sid, starts):
    return S[sid]["p"][starts[:, None] + np.arange(K.HORIZON)[None, :]]


def build(S, ids, chans, stride):
    X, Y = [], []
    for sid in ids:
        st = K.windows(S, sid, stride); X.append(feats(S, sid, st, chans)); Y.append(targets(S, sid, st))
    return np.concatenate(X), np.concatenate(Y)


def fit_all(X, Y):
    """Return (xm, ym, eigvals, V, XtY) so ridge solutions for any alpha come from one eigendecomposition."""
    xm, ym = X.mean(0), Y.mean(0); Xc, Yc = X - xm, Y - ym
    G = Xc.T @ Xc; w, V = np.linalg.eigh(G)
    return xm, ym, w, V, V.T @ (Xc.T @ Yc)


def coef(fit, alpha):
    xm, ym, w, V, VtXtY = fit
    return V @ (VtXtY / (w + alpha)[:, None]), xm, ym


def ev_for(S, ids, chans, B, xm, ym):
    out = {}
    for sid in ids:
        st = K.windows(S, sid, K.STRIDE); p = S[sid]["p"]
        out[sid] = dict(starts=st, pred=((feats(S, sid, st, chans) - xm) @ B + ym).astype(np.float32),
                        truth=targets(S, sid, st), last=p[st - 1])
    return out


def mae_of(ev):
    return float(np.mean([np.abs(d["pred"] - d["truth"]).mean() for d in ev.values()]))


def save_ev(path, ev):
    np.savez(path, **{f"{sid}|{k}": v for sid, d in ev.items() for k, v in d.items()})


def main():
    S = K.load_cache(); sp = json.load(open(K.SPLIT_FILE)); out = {}
    for name, chans in KINDS.items():
        X, Y = build(S, sp["train"], chans, 4); fit = fit_all(X, Y)
        val = {}
        for a in ALPHAS:
            B, xm, ym = coef(fit, a); val[a] = mae_of(ev_for(S, sp["validation"], chans, B, xm, ym))
        best = min(val, key=val.get)
        B, xm, ym = coef(fit, best)
        evv = ev_for(S, sp["validation"], chans, B, xm, ym); evt = ev_for(S, sp["test"], chans, B, xm, ym)   # test scored once, after alpha is fixed
        tag = name.replace(" + ", "_").replace(" ", "_")
        save_ev(os.path.join(RES, f"val_forecasts_linear_{tag}.npz"), evv); save_ev(os.path.join(RES, f"test_forecasts_linear_{tag}.npz"), evt)
        out[name] = dict(n_train_windows=int(len(X)), n_features=int(X.shape[1]), alpha_grid=[float(a) for a in ALPHAS],
                         validation_mae_by_alpha={f"{a:g}": v for a, v in val.items()}, chosen_alpha=float(best),
                         validation_mae=val[best], test_mae=mae_of(evt), tag=tag)
        edge = " (EDGE OF GRID)" if best in (ALPHAS[0], ALPHAS[-1]) else ""
        print(f"{name:<28} train windows {len(X)}, features {X.shape[1]}, alpha {best:g}{edge}, validation MAE {val[best]:.4f}, test MAE {out[name]['test_mae']:.4f}", flush=True)
    json.dump(out, open(os.path.join(RES, "linear_ridge.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
