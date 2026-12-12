#!/usr/bin/env python3
"""Does the per-person whole-recording z-scoring (a mild look-ahead) matter? Re-scale every person with mean/SD from the first 60 s of the
usable recording only (causal for windows that start after 60 s), and compare per-person improvement over persistence under both scalings on
windows that start at or after 60 s (sample 960). Models: zero-shot Chronos-2 pupil only / + breathing, and linear ridge pupil only (alpha re-tuned on validation)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kluger_common as K, kluger_forecast as F, kluger_linear as L

S0 = K.load_cache(); sp = json.load(open(K.SPLIT_FILE)); N60 = 60 * K.FS
S1 = {}
for s, d in S0.items():
    S1[s] = dict(p=(d["p"] - d["p"][:N60].mean()) / d["p"][:N60].std(), r=(d["r"] - d["r"][:N60].mean()) / d["r"][:N60].std(), im=d["im"])
scale_ratio = np.array([S0[s]["p"][:N60].std() for s in S0])      # SD of first 60 s in whole-recording z units (1 = same scale)
print(f"first-60-s SD in whole-recording z units: min {scale_ratio.min():.2f}, median {np.median(scale_ratio):.2f}, max {scale_ratio.max():.2f}")
ids = sp["validation"] + sp["test"]
K_windows = lambda S, sid, stride=K.STRIDE: np.arange(N60, len(S[sid]["p"]) - K.HORIZON + 1, stride)
K.windows = K_windows                        # evaluation windows now start at >= 60 s for BOTH scalings
from chronos import Chronos2Pipeline
pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
res = {}
for name, S in (("whole-recording scaling", S0), ("first-60-s scaling", S1)):
    row = {}
    for cond, kind in (("zero-shot pupil only", "none"), ("zero-shot + breathing", "res")):
        ev = F.evaluate(pipe, S, ids, kind)
        row[cond] = {s: 100 * (1 - np.abs(d["pred"] - d["truth"]).mean() / np.abs(d["truth"] - d["last"][:, None]).mean()) for s, d in ev.items()}
    # linear ridge pupil only, alpha re-tuned on validation
    X, Y = L.build(S, sp["train"], ("p",), 4); fit = L.fit_all(X, Y); best, bv = None, 9
    for a in L.ALPHAS:
        B, xm, ym = L.coef(fit, a); v = L.mae_of(L.ev_for(S, sp["validation"], ("p",), B, xm, ym))
        if v < bv: best, bv = a, v
    B, xm, ym = L.coef(fit, best); ev = L.ev_for(S, ids, ("p",), B, xm, ym)
    row["linear pupil only"] = {s: 100 * (1 - np.abs(d["pred"] - d["truth"]).mean() / np.abs(d["truth"] - d["last"][:, None]).mean()) for s, d in ev.items()}
    res[name] = row
out = {}
for cond in res["whole-recording scaling"]:
    a = np.array([res["whole-recording scaling"][cond][s] for s in ids]); b = np.array([res["first-60-s scaling"][cond][s] for s in ids])
    out[cond] = dict(mean_improvement_whole=float(a.mean()), mean_improvement_first60=float(b.mean()), max_abs_person_diff_pct_points=float(np.abs(a - b).max()),
                     mean_abs_person_diff_pct_points=float(np.abs(a - b).mean()))
    print(f"{cond:<24} mean per-person improvement over persistence: whole {a.mean():.2f}%  first-60s {b.mean():.2f}%  | per-person |difference|: mean {np.abs(a-b).mean():.2f}, max {np.abs(a-b).max():.2f} percentage points  (16 val+test people)")
json.dump(out, open(os.path.join(K.HERE, "results", "scaling_check.json"), "w"), indent=1)
