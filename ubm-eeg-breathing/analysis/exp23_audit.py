"""Experiment 2/3 Stage 1, step 1: audit of block labels and class balance in prepped_clean/ for the all-70 split.  Run from ~/fm-finetune/ubm.  Writes results/exp23_audit.json"""
import json, os, numpy as np
sp = json.load(open("splits/all70_stratified_split.json")); TASKS = ["med1breath", "med2", "think1", "think2"]
rows = []
for k in ("train", "val", "test"):
    for s in sp[k]:
        for t in TASKS:
            f = f"prepped_clean/{s}_{t}.npz"
            if not os.path.exists(f): rows.append(dict(split=k, sub=s, task=t, group=sp["group"][s], exists=False)); continue
            d = np.load(f); has = "resp_clean" in d.files; e = d["eeg_clean"].astype(bool); r = d["resp_clean"].astype(bool) if has else np.zeros_like(e)
            rows.append(dict(split=k, sub=s, task=t, group=sp["group"][s], exists=True, has_resp=has, n_all=int(len(e)), n_eeg=int(e.sum()), n_resp=int(r.sum()), n_both=int((e & r).sum())))
R = [r for r in rows if r["exists"]]; cls = lambda t: "med" if t.startswith("med") else "think"
def agg(sel):
    out = {}
    for r in R:
        if sel(r): out.setdefault(r["task"], dict(blocks=0, n_all=0, n_eeg=0, n_both=0)); o = out[r["task"]]; o["blocks"] += 1; o["n_all"] += r["n_all"]; o["n_eeg"] += r["n_eeg"]; o["n_both"] += r["n_both"]
    return out
tab = {k: {g: agg(lambda r, k=k, g=g: r["split"] == k and r["group"] == g) for g in ("meditator", "control", None)} for k in ("train", "val", "test")}
for k in tab: tab[k]["all"] = tab[k].pop(None) if None in tab[k] else agg(lambda r, k=k: r["split"] == k)
tab = {k: {g: agg(lambda r, k=k, g=g: r["split"] == k and (g == "all" or r["group"] == g)) for g in ("all", "meditator", "control")} for k in ("train", "val", "test")}
part = {}
for r in R:
    p = part.setdefault(r["sub"], dict(split=r["split"], group=r["group"], tasks=[], med_both=0, think_both=0, med_eeg=0, think_eeg=0)); p["tasks"].append(r["task"]); p[cls(r["task"]) + "_both"] += r["n_both"]; p[cls(r["task"]) + "_eeg"] += r["n_eeg"]
flags = {s: dict(split=p["split"], group=p["group"], tasks=p["tasks"], med_both=p["med_both"], think_both=p["think_both"], med_eeg=p["med_eeg"], think_eeg=p["think_eeg"]) for s, p in part.items() if p["med_both"] < 5 or p["think_both"] < 5 or p["med_eeg"] < 5 or p["think_eeg"] < 5 or len(p["tasks"]) < 4}
missing = [r for r in rows if not r["exists"]]
json.dump(dict(per_block=rows, table=tab, participants=part, flagged=flags, missing_blocks=missing), open("results/exp23_audit.json", "w"), indent=1)
for k in tab:
    for g in tab[k]:
        t = tab[k][g]; print(k, g, {c: (t[c]["blocks"], t[c]["n_all"], t[c]["n_eeg"], t[c]["n_both"]) for c in TASKS if c in t}, "| med both", sum(t[c]["n_both"] for c in t if c.startswith("med")), "think both", sum(t[c]["n_both"] for c in t if c.startswith("think")), "| med eeg", sum(t[c]["n_eeg"] for c in t if c.startswith("med")), "think eeg", sum(t[c]["n_eeg"] for c in t if c.startswith("think")))
print("blocks without resp:", [(r["sub"], r["task"]) for r in R if not r["has_resp"]]); print("missing block files:", [(r["sub"], r["task"]) for r in missing]); print("FLAGGED:"); [print(" ", s, v) for s, v in flags.items()]
print("test participants:"); [print(" ", s, part[s]) for s in sp["test"]]
