"""Runner: for each block of the n=70 participants having >=1 clean run (prepped_clean masks), download .bdf, run exact cleaning, save CSD/AR features, delete .bdf.
Usage: python run_uv_csd_features.py [--workers 4] [--subs sub-021] [--tasks med1breath] [--limit N]"""
import argparse, json, os, subprocess, sys, time, traceback, glob
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
S3 = "https://s3.amazonaws.com/openneuro.org/ds003969"; REF = "prepped_clean"; FEAT = "csd_uv_features"; SCR = "csd_uv_features/_scratch"
def plan(subs=None, tasks=None):
    import prep_uv_csd_features as U
    names = json.load(open("results/topo_all64_sinusoid_all74.json"))["participants"]; B = []
    for s in names:
        for t in ["med1breath", "med2", "think1", "think2"]:
            f = f"{REF}/{s}_{t}.npz"
            if not os.path.exists(f) or (subs and s not in subs) or (tasks and t not in tasks): continue
            d = np.load(f)
            if "resp_clean" in d.files and any(True for _ in U.runs_of(d)): B.append((s, t))
    return B
def done(s, t): return os.path.exists(f"{FEAT}/meta/{s}_{t}.json") and os.path.exists(f"{FEAT}/{s}_{t}.npz")
def work(sub, task, tmp_root):
    import prep_ds003969_clean as P, prep_uv_csd_features as U
    t0 = time.time(); tmp = os.path.join(tmp_root, f"w{os.getpid()}"); os.makedirs(tmp, exist_ok=True); fn = f"{sub}_task-{task}_eeg.bdf"; path = os.path.join(tmp, fn); part = path + ".part"; last = None
    try:
        for attempt in range(1, 5):
            try:
                subprocess.run(["curl", "-s", "-f", "--retry", "3", "--retry-delay", "5", "-o", part, f"{S3}/{sub}/eeg/{fn}"], check=True); os.replace(part, path); break
            except subprocess.CalledProcessError as e:
                last = repr(e); time.sleep(10 * attempt)
                for f in (part, path):
                    if os.path.exists(f): os.remove(f)
        else: return dict(sub=sub, task=task, ok=False, err="download failed: " + str(last))
        m = P.prep_block_clean(sub, task, SCR, path, U.make_proc(sub, task, REF, FEAT))
        # consistency with the existing prepped_clean pass
        new = np.load(f"{SCR}/{sub}_{task}.npz"); old = np.load(f"{REF}/{sub}_{task}.npz"); oj = json.load(open(f"{REF}/{sub}_{task}.json"))
        cj = json.load(open(f"{FEAT}/meta/{sub}_{task}.json"))
        cj.update(eeg_clean_equal=bool(np.array_equal(new["eeg_clean"], old["eeg_clean"])), resp_clean_equal=bool(np.array_equal(new["resp_clean"], old["resp_clean"])), resp_patch_max_abs_diff=float(np.abs(new["resp_patch"] - old["resp_patch"]).max()),
                  n_ica_rejected_new=int(m["ica"]["n_rejected"]), n_ica_rejected_old=int(oj["ica"]["n_rejected"]), bad_channels_equal=bool(m["bad_channels"] == oj["bad_channels"]), ica_rejected_ic_equal=bool([r["ic"] for r in m["ica"]["rejected"]] == [r["ic"] for r in oj["ica"]["rejected"]]), seconds=round(time.time() - t0, 1))
        json.dump(cj, open(f"{FEAT}/meta/{sub}_{task}.json", "w"), indent=1)
        for f in (f"{SCR}/{sub}_{task}.npz", f"{SCR}/{sub}_{task}.json"): os.remove(f)
        return dict(sub=sub, task=task, ok=True, rows=cj["rows"], eeg_eq=cj["eeg_clean_equal"], resp_eq=cj["resp_clean_equal"], ica_new=cj["n_ica_rejected_new"], ica_old=cj["n_ica_rejected_old"], ic_eq=cj["ica_rejected_ic_equal"], seconds=cj["seconds"])
    except Exception as e:
        return dict(sub=sub, task=task, ok=False, err=repr(e), tb=traceback.format_exc()[-1800:])
    finally:
        for f in (path, part):
            if os.path.exists(f): os.remove(f)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--subs", nargs="*"); ap.add_argument("--tasks", nargs="*"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--tmp", default="tmp_bdf_clean"); a = ap.parse_args()
    for d in (FEAT, f"{FEAT}/meta", SCR, a.tmp): os.makedirs(d, exist_ok=True)
    allb = plan(a.subs, a.tasks); todo = [b for b in allb if not done(*b)]
    if a.limit: todo = todo[:a.limit]
    print(f"{len(allb)} blocks in plan, {len(allb) - len([b for b in allb if not done(*b)])} done, {len(todo)} to run, {a.workers} workers", flush=True)
    fails = []; t0 = time.time(); k = 0; ex = ProcessPoolExecutor(a.workers)
    with open(f"{FEAT}/_progress.jsonl", "a") as pg:
        futs = [ex.submit(work, s, t, a.tmp) for s, t in todo]
        for f in as_completed(futs):
            r = f.result(); k += 1; pg.write(json.dumps(r) + "\n"); pg.flush()
            if not r["ok"]: fails.append(r)
            el = time.time() - t0; print(f"[{k}/{len(todo)}] {r['sub']} {r['task']} " + (("ok " + str({q: r[q] for q in ('rows', 'eeg_eq', 'resp_eq', 'ica_new', 'ica_old', 'ic_eq', 'seconds')})) if r["ok"] else "FAIL " + r["err"][:200]) + f" | {el / 60:.1f} min, eta {el / k * (len(todo) - k) / 60:.1f} min", flush=True)
    json.dump(fails, open(f"{FEAT}/_failed.json", "w"), indent=1); print(f"finished: {k - len(fails)} ok, {len(fails)} failed", flush=True)
    for p in list(getattr(ex, "_processes", {}).values()): p.terminate()
    ex.shutdown(wait=False, cancel_futures=True); os._exit(0)
