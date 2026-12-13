"""Recreate splits/all70_stratified_split.json (train 48 / validation 11 / test 11 participants).

The 70 participants are those with at least 150 s of clean EEG and clean breathing
(the `participants` list in results/topo_all64_sinusoid_all74.json). Groups come from
splits/participants_ds003969.tsv (control = 'ctr'; meditator = htr, tm, vip or sny).
Within each stratum (controls first, then meditators) the sorted identifiers are permuted
with numpy default_rng(20261213) and allocated train / validation / test in that order.
This script was written afterwards to document the split; it reproduces the committed
split exactly (checked by the assertion at the end).
"""
import csv
import json

ALLOC = {"control": {"train": 11, "val": 2, "test": 3}, "meditator": {"train": 37, "val": 9, "test": 8}}

if __name__ == "__main__":
    import numpy as np
    ids = json.load(open("results/topo_all64_sinusoid_all74.json"))["participants"]
    pt = {r["participant_id"]: r for r in csv.DictReader(open("splits/participants_ds003969.tsv"), delimiter="\t")}
    group = {s: ("control" if pt[s]["group"] == "ctr" else "meditator") for s in ids}
    rng = np.random.default_rng(20261213)
    out = {"train": [], "val": [], "test": []}
    for stratum in ("control", "meditator"):
        members = sorted(s for s in ids if group[s] == stratum)
        members = [members[i] for i in rng.permutation(len(members))]
        i = 0
        for part in ("train", "val", "test"):
            n = ALLOC[stratum][part]
            out[part] += members[i:i + n]
            i += n
    ref = json.load(open("splits/all70_stratified_split.json"))
    for part in out:
        assert sorted(out[part]) == sorted(ref[part]), part
    assert not (set(out["train"]) & set(out["val"]) or set(out["train"]) & set(out["test"]) or set(out["val"]) & set(out["test"]))
    print("split reproduced:", {k: len(v) for k, v in out.items()})
