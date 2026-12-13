"""Merge the four per-region outputs of fz_rois_128hz_01s_all74.py into results/fz_rois_128hz_01s_all74.json
(the file read by make_tables_all74.py). Written afterwards to document the merge, which was originally done inline;
the structure matches the merged file used for the results (keys: description, results, roi_channels,
group_results, group_definition; each keyed by region)."""
import json

ROIS = ["fz", "fz_cluster", "acc_midline", "global64"]

if __name__ == "__main__":
    parts = {r: json.load(open(f"results/fz_rois_128hz_01s_all74_{r}.json")) for r in ROIS}
    out = {"description": "Merged per-ROI outputs of fz_rois_128hz_01s_all74.py (128 Hz, 0.1-s step, all ds003969 participants with a Resp channel)",
           "results": {r: p["results"] for r, p in parts.items()},
           "roi_channels": {r: p["roi_channels"] for r, p in parts.items()},
           "group_results": {r: p["group_results"] for r, p in parts.items()},
           "group_definition": parts["fz"]["group_definition"]}
    json.dump(out, open("results/fz_rois_128hz_01s_all74.json", "w"), indent=1)
    print("merged", ROIS)
