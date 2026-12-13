"""[all-74 version] Resumable multi-worker runner for prep_ds003969_clean.py on the 20-participant pilot (splits/pilot20_subjects.json, 80 blocks).
Per block: skip if .npz (with eeg_clean) and .json exist; else download the .bdf from OpenNeuro S3 into a per-worker temp folder (curl, retries), run prep_block_clean, verify
the .npz loads, has the expected keys and finite values, and delete the .bdf immediately (also on failure).  Usage: python run_prep_clean_pilot20.py [--workers 4] [--subs sub-021]"""
import argparse, json, os, subprocess, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S3 = "https://s3.amazonaws.com/openneuro.org/ds003969"; TASKS = ["med1breath", "med2", "think1", "think2"]
NEED = ("x", "pos", "starts_s", "eeg_clean", "phase_sc", "phase_R", "resp_patch", "resp_feat", "resp_slip_frac", "resp_peak_to_median", "resp_patch_R", "resp_clean")
def plan_pilot(subs=None):
    j = json.load(open(os.path.join(HERE, "..", "splits/pilot20_subjects.json"))); L = j["train"] + j["val"] + j["test"]
    return [(s, t) for s in sorted(L) if (not subs or s in subs) for t in TASKS]
def is_done(out, s, t):
    n, j = f"{out}/{s}_{t}.npz", f"{out}/{s}_{t}.json"
    if not (os.path.exists(n) and os.path.exists(j)): return False
    try: return "eeg_clean" in np.load(n).files and "n_both_clean" in json.load(open(j))
    except Exception: return False
def plan(subs=None):
    S = json.load(open(os.path.join(HERE, "..", "splits/ds003969_split.json")))["subjects"]
    return [(s, t) for s in sorted(S) for t in TASKS if S[s]["resp_blocks"].get(t) and (not subs or s in subs)]
_proc = None
def _init():
    global _proc; sys.path.insert(0, HERE)
    from universal_brain import load_processor; _proc = load_processor("small", device="eeg")
def work(sub, task, out, tmp_root):
    import prep_ds003969_clean as P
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
        m = P.prep_block_clean(sub, task, out, path, _proc)
        d = np.load(f"{out}/{sub}_{task}.npz"); miss = [k for k in NEED if k not in d.files]
        if miss: return dict(sub=sub, task=task, ok=False, err=f"missing keys {miss}")
        for k in ("x", "phase_sc", "resp_slip_frac", "resp_peak_to_median", "resp_patch_R", "resp_feat", "resp_patch"):
            if not np.isfinite(d[k].astype(np.float32)).all(): return dict(sub=sub, task=task, ok=False, err=f"non-finite values in {k}")
        return dict(sub=sub, task=task, ok=True, n_windows=m["n_windows"], n_eeg_clean=m["n_eeg_clean"], n_resp_clean=m["n_resp_clean"], n_both=m["n_both_clean"], n_ica_rejected=m["ica"]["n_rejected"], seconds=round(time.time() - t0, 1))
    except Exception as e:
        return dict(sub=sub, task=task, ok=False, err=repr(e), tb=traceback.format_exc()[-1800:])
    finally:
        for f in (path, part):
            if os.path.exists(f): os.remove(f)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", default="prepped_clean"); ap.add_argument("--tmp", default="tmp_bdf_clean"); ap.add_argument("--subs", nargs="*", default=None); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.tmp, exist_ok=True)
    allb = plan(a.subs); todo = [b for b in allb if not is_done(a.out, *b)]
    if a.limit: todo = todo[:a.limit]
    print(f"{len(allb)} blocks in plan, {len(allb) - len([b for b in allb if not is_done(a.out, *b)])} done, {len(todo)} to run, {a.workers} workers", flush=True)
    fails = []; t0 = time.time(); done = 0; ex = ProcessPoolExecutor(a.workers, initializer=_init)
    with open(f"{a.out}/_progress_all74.jsonl", "a") as pg:
        futs = [ex.submit(work, s, t, a.out, a.tmp) for s, t in todo]
        for f in as_completed(futs):
            r = f.result(); done += 1; pg.write(json.dumps(r) + "\n"); pg.flush()
            if not r["ok"]: fails.append(r)
            el = time.time() - t0; print(f"[{done}/{len(todo)}] {r['sub']} {r['task']} {('ok ' + str({k: r[k] for k in ('n_windows','n_eeg_clean','n_resp_clean','n_both','n_ica_rejected','seconds')})) if r['ok'] else 'FAIL ' + r['err'][:150]} | {el/60:.1f} min, eta {el/done*(len(todo)-done)/60:.1f} min", flush=True)
    json.dump(fails, open(f"{a.out}/_failed_all74.json", "w"), indent=1); print(f"finished: {done - len(fails)} ok, {len(fails)} failed", flush=True)
    for p in list(getattr(ex, "_processes", {}).values()): p.terminate()
    ex.shutdown(wait=False, cancel_futures=True); os._exit(0)
