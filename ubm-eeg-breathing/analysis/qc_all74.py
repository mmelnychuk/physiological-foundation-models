"""Aggregate qc_all74.json (all 74 ds003969 participants with a Resp channel, 294 Resp-bearing blocks) from prepped_clean/ (run from ~/fm-finetune/ubm)."""
import json, os, collections, statistics, shutil
import numpy as np
out = "prepped_clean"; split = json.load(open("splits/ds003969_split.json"))["subjects"]
plan = [(s, t) for s in sorted(split) for t in ["med1breath", "med2", "think1", "think2"] if split[s]["resp_blocks"].get(t)]; keep = sorted({s for s, _ in plan})
pil = json.load(open("splits/pilot20_subjects.json")); pilot = set(pil["train"] + pil["val"] + pil["test"])
failed = json.load(open(f"{out}/_failed_all74.json")) if os.path.exists(f"{out}/_failed_all74.json") else []
rows = []; missing = []
for sub, task in plan:
    jp, npz = f"{out}/{sub}_{task}.json", f"{out}/{sub}_{task}.npz"
    if not (os.path.exists(jp) and os.path.exists(npz)): missing.append(f"{sub}_{task}"); continue
    m = json.load(open(jp)); d = np.load(npz); ic = m["ica"]
    rows.append(dict(sub=sub, task=task, group=split[sub]["group"], split=split[sub]["split"], n=int(m["n_windows"]), eeg=int(d["eeg_clean"].sum()), resp=int(d["resp_clean"].sum()),
        both=int((d["eeg_clean"].astype(bool) & d["resp_clean"].astype(bool)).sum()), fs=float(m["fs"]), dur=float(m["dur_s"]), keys=sorted(d.files), bads=m["bad_channels"],
        n_good=m["n_good"], masked=float(m["masked_movement_frac"]), nbad_seg=m["n_bad_segments"], nrej=ic["n_rejected"], byc=ic["rejected_by_class"], n_iter=ic["n_iter"], ncomp=ic["n_components"],
        finite=bool(m["x_finite"]), pilot=sub in pilot, clamp=float(m["x_frac_clamped"]), absmax=float(m["x_absmax"]),
        var_alpha_unmasked=m["variance_removed_by_ICA"].get("removed_frac_8-13Hz_unmasked"), var_alpha_all=m["variance_removed_by_ICA"].get("removed_frac_8-13Hz_all")))
def pct(a, b): return round(100 * a / b, 2) if b else None
def summ(rs):
    n = sum(r["n"] for r in rs)
    return dict(n_blocks=len(rs), n_windows=n, n_eeg_clean=sum(r["eeg"] for r in rs), pct_eeg_clean=pct(sum(r["eeg"] for r in rs), n), n_resp_clean=sum(r["resp"] for r in rs), pct_resp_clean=pct(sum(r["resp"] for r in rs), n),
                n_both=sum(r["both"] for r in rs), pct_eeg_and_resp_clean=pct(sum(r["both"] for r in rs), n))
by = lambda key: {k: summ([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})}
cnt = collections.Counter(ch for r in rows for ch in r["bads"]); nb = [len(r["bads"]) for r in rows]
classes = ["eye blink", "muscle artifact", "heart beat", "line noise", "channel noise"]
def rng(v): v = np.array(v, float); return dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()), mean=round(float(v.mean()), 2), total=int(v.sum()))
ica_rej = {c: rng([r["byc"].get(c, 0) for r in rows]) for c in classes}; ica_rej["all_artefact_classes"] = rng([r["nrej"] for r in rows])
ms = np.array([r["masked"] for r in rows]) * 100
per_sub = collections.defaultdict(lambda: [0, 0, 0, 0])
for r in rows:
    p = per_sub[r["sub"]]; p[0] += r["both"]; p[1] += r["n"]; p[2] += r["eeg"]; p[3] += r["resp"]
sub_both = {s: round(100 * a / b, 1) for s, (a, b, _, _) in per_sub.items()}
med_n = statistics.median(r["n"] for r in rows)
an = dict(zero_both_clean_blocks=[f"{r['sub']}_{r['task']}" for r in rows if r["both"] == 0],
    under_25pct_both_blocks=[f"{r['sub']}_{r['task']} ({100*r['both']/r['n']:.0f}%)" for r in rows if r["both"] < 0.25 * r["n"]],
    under_50pct_eeg_clean_blocks=[f"{r['sub']}_{r['task']} ({100*r['eeg']/r['n']:.0f}%)" for r in rows if r["eeg"] < 0.5 * r["n"]],
    non_1024Hz_blocks=[f"{r['sub']}_{r['task']} ({r['fs']:.0f} Hz)" for r in rows if r["fs"] != 1024.0],
    short_recordings=[f"{r['sub']}_{r['task']} ({r['dur']:.0f} s)" for r in rows if r["n"] < 0.9 * med_n],
    non_finite_x=[f"{r['sub']}_{r['task']}" for r in rows if not r["finite"]], blocks_with_clamped_samples=[f"{r['sub']}_{r['task']} ({r['clamp']:.2e})" for r in rows if r["clamp"] > 0],
    bad_channels_ge6=[f"{r['sub']}_{r['task']}: {r['bads']}" for r in rows if len(r["bads"]) >= 6],
    masked_ge_10pct=[f"{r['sub']}_{r['task']} ({100*r['masked']:.1f}%)" for r in rows if r["masked"] >= 0.10],
    ica_hit_max_iter_500=sum(r["n_iter"] >= 500 for r in rows), ica_eye_blink_zero_rejected_blocks=sum(r["byc"].get("eye blink", 0) == 0 for r in rows),
    participants_under_25pct_both_clean=sorted(s for s, p in sub_both.items() if p < 25), participants_under_50pct_both_clean=sorted(s for s, p in sub_both.items() if p < 50), n_participants_under_150s_both_clean=sum(1 for s in per_sub if per_sub[s][0] * 8 < 150), blocks_attempted=len(plan), blocks_with_output=len(rows))
schema = collections.Counter(tuple(r["keys"]) for r in rows); disk = shutil.disk_usage(os.path.expanduser("~"))
size = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out))
ROI8 = ["Fz", "F1", "F2", "AFz", "FCz", "FC1", "FC2", "Cz"]
roi_bad = {c: [f"{r['sub']}_{r['task']}" for r in rows if c in r["bads"]] for c in ROI8}
part_rows = collections.defaultdict(list)
for r in rows: part_rows[r["sub"]].append(r)
partial = {s: dict(group=split[s]["group"], resp_blocks=split[s]["resp_blocks"], blocks_processed=[r["task"] for r in part_rows[s]], both_clean_windows=sum(r["both"] for r in part_rows[s]), windows=sum(r["n"] for r in part_rows[s])) for s in split if split[s]["resp_stratum"] == "resp_partial"}
by_pilot = dict(pilot_20=summ([r for r in rows if r["pilot"]]), new_54=summ([r for r in rows if not r["pilot"]]))
res = dict(pipeline="prep_ds003969_clean.py (Melnychuk et al. 2021 style cleaning + ICLabel fitted 1-100 Hz applied 1-40 Hz)", plan_blocks=len(plan), plan_participants=len(keep), blocks_succeeded=len(rows), blocks_failed=len(failed), blocks_missing_output=missing, failed_detail=failed,
    npz_schema=dict(n_distinct_key_sets=len(schema), keys=list(schema.most_common(1)[0][0])), tmp_bdf_clean_files_left=sum(len(f) for _, _, f in os.walk("tmp_bdf_clean")), prepped_clean_size_GB=round(size / 1e9, 3), mac_free_disk_GB=round(disk.free / 1e9, 1),
    overall=summ(rows), by_pilot_vs_new=by_pilot, roi_electrodes_flagged_bad_or_interpolated={c: dict(n_blocks=len(v), blocks=v) for c, v in roi_bad.items()}, partial_resp_participant=partial, n_participants_with_rows=len(part_rows), clamped_blocks_n=sum(r["clamp"] > 0 for r in rows), max_clamp_pct=round(100 * max(r["clamp"] for r in rows), 3), by_split=by("split"), by_group=by("group"), by_task=by("task"),
    participants_by_split={s: len({r["sub"] for r in rows if r["split"] == s}) for s in ("train", "val", "test")},
    bad_channels=dict(mean_per_block=round(float(np.mean(nb)), 2), median=float(np.median(nb)), max=int(max(nb)), distribution=dict(sorted(collections.Counter(nb).items())), top=[dict(ch=c, n_blocks=n, pct_blocks=round(100 * n / len(rows), 1)) for c, n in cnt.most_common(12)]),
    masked_movement_pct_per_block=dict(median=round(float(np.median(ms)), 2), mean=round(float(ms.mean()), 2), min=round(float(ms.min()), 2), max=round(float(ms.max()), 2), q90=round(float(np.percentile(ms, 90)), 2), seconds_total=int(sum(r["nbad_seg"] for r in rows))),
    ica_rejected_per_block_by_class=ica_rej, ica_n_components=rng([r["ncomp"] for r in rows]),
    alpha_variance_removed_by_ICA_pct=dict(all_samples_median=round(100 * float(np.median([r["var_alpha_all"] for r in rows])), 1), unmasked_median=round(100 * float(np.median([r["var_alpha_unmasked"] for r in rows])), 1),
        unmasked_max=round(100 * float(max(r["var_alpha_unmasked"] for r in rows)), 1)),
    per_participant_pct_both_clean=sub_both, anomalies=an, median_windows_per_block=med_n)
json.dump(res, open("qc_all74.json", "w"), indent=1); json.dump(rows, open("audit/clean_block_rows_all74.json", "w"))
print(json.dumps({k: v for k, v in res.items() if k not in ("per_participant_pct_both_clean",)}, indent=1))
