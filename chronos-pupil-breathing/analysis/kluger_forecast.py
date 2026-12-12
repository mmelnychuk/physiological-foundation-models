#!/usr/bin/env python3
"""Chronos-2 on Kluger et al. 2024 resting data: forecast the next 3 s of pupil (16 Hz, 48 steps) from 32 s of context,
with and without breathing as a past covariate. Subcommands: baselines | finetune | report.
Run from the repo root:  python analysis/kluger_forecast.py baselines --device cpu"""
import argparse, json, os, sys, time, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kluger_common as K

RES = os.path.join(K.HERE, "results")
COND = {"pupil only": "none", "+ breathing": "res", "+ shifted breathing": "shuf"}


def shifted(r):
    return np.roll(r, len(r) // 3)       # circular shift by a third of the recording: keeps breathing statistics, destroys timing


def cov_series(S, sid, kind):
    return None if kind == "none" else (S[sid]["r"] if kind == "res" else shifted(S[sid]["r"]))


def window_inputs(S, sid, starts, kind):
    p = S[sid]["p"]; r = cov_series(S, sid, kind)
    out = []
    for s in starts:
        d = {"target": p[s - K.CONTEXT:s]}
        if r is not None:
            d["past_covariates"] = {"respiration": r[s - K.CONTEXT:s]}
        out.append(d)
    return out


def predict_median(pipe, inputs, bs=64):
    o = pipe.predict(inputs, prediction_length=K.HORIZON, context_length=K.CONTEXT, batch_size=bs)
    qs = np.array(pipe.quantiles); i = int(np.argmin(np.abs(qs - 0.5)))
    return np.stack([x[0, i].float().cpu().numpy() for x in o])


def evaluate(pipe, S, ids, kind, stride=K.STRIDE, tag=""):
    """Median forecast MAE per participant window. Returns dict sid -> dict(starts, truth, pred, last)."""
    out = {}
    for sid in ids:
        st = K.windows(S, sid, stride); p = S[sid]["p"]
        pred = predict_median(pipe, window_inputs(S, sid, st, kind))
        out[sid] = dict(starts=st, pred=pred, truth=np.stack([p[s:s + K.HORIZON] for s in st]), last=p[st - 1])
    return out


def table(ev):
    """per participant MAE of persistence / zero-forecast / model, and window flags."""
    return None


def cmd_prep(a):
    """Build the 16 Hz cache from data/kluger/preproc/*.mat (run download_kluger.py first) and check the saved split exists."""
    S, info = K.build_cache(); print(f"cached {len(S)} participants; split file: {K.SPLIT_FILE} exists = {os.path.exists(K.SPLIT_FILE)}")


def cmd_baselines(a):
    from chronos import Chronos2Pipeline
    S = K.load_cache(); sp = json.load(open(K.SPLIT_FILE)); ids = sp["validation"] + sp["test"]
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=a.device)
    import torch; torch.manual_seed(0)
    res = {}
    for name, kind in COND.items():
        t0 = time.time(); ev = evaluate(pipe, S, ids, kind); dt = time.time() - t0
        nwin = sum(len(v["starts"]) for v in ev.values())
        print(f"zero-shot {name}: {nwin} windows, {dt:.0f} s ({dt/nwin*1000:.0f} ms/window)", flush=True)
        res[name] = ev
    np.savez(os.path.join(RES, "zeroshot_forecasts.npz"),
             **{f"{n}|{sid}|{k}": v for n, ev in res.items() for sid, d in ev.items() for k, v in d.items()})


def train_inputs(S, ids, kind):
    out = []
    for sid in ids:
        d = {"target": S[sid]["p"]}
        r = cov_series(S, sid, kind)
        if r is not None:
            d["past_covariates"] = {"respiration": r}
        out.append(d)
    return out


def val_inputs(S, ids, kind, stride=96):
    out = []
    for sid in ids:
        p = S[sid]["p"]; r = cov_series(S, sid, kind)
        for s in K.windows(S, sid, stride):
            d = {"target": p[s - K.CONTEXT:s + K.HORIZON]}       # last 48 steps are the validation target
            if r is not None:
                d["past_covariates"] = {"respiration": r[s - K.CONTEXT:s + K.HORIZON]}
            out.append(d)
    return out


def save_ev(path, ev):
    np.savez(path, **{f"{sid}|{k}": v for sid, d in ev.items() for k, v in d.items()})


def cmd_finetune(a):
    import importlib.util
    if importlib.util.find_spec("peft") is None:
        raise SystemExit("peft not installed: refusing to fall back to full fine-tuning")
    import torch
    from transformers import EarlyStoppingCallback
    from chronos import Chronos2Pipeline
    S = K.load_cache(); sp = json.load(open(K.SPLIT_FILE))
    base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=a.device)
    tag = f"{a.kind}_lr{a.lr:g}_seed{a.seed}" + ("" if a.steps == 400 else f"_s{a.steps}"); out = os.path.join(RES, "ckpt", tag)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    bs = 16 if a.kind == "none" else 32      # batch counts series incl. covariates: 16 windows per step either way
    t0 = time.time()
    ft = base.fit(train_inputs(S, sp["train"], a.kind), prediction_length=K.HORIZON, validation_inputs=val_inputs(S, sp["validation"], a.kind),
                  finetune_mode="lora", learning_rate=a.lr, num_steps=a.steps, batch_size=bs, context_length=K.CONTEXT, min_past=256,
                  output_dir=out, disable_tqdm=True, remove_printer_callback=False, save_steps=50, eval_steps=50, logging_steps=50, seed=a.seed, **({"optim": a.optim} if a.optim else {}),
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)])
    train_s = time.time() - t0
    tstate = json.load(open(os.path.join(out, sorted([d for d in os.listdir(out) if d.startswith("checkpoint")], key=lambda x: int(x.split("-")[1]))[-1], "trainer_state.json")))
    log = [h for h in tstate["log_history"]]
    # validation forecast MAE on the same windows as the zero-shot baselines (validation participants only; test is NOT touched here)
    ev = evaluate(ft, S, sp["validation"], a.kind)
    save_ev(os.path.join(out, "val_forecasts.npz"), ev)
    mae = float(np.mean([np.abs(d["pred"] - d["truth"]).mean() for d in ev.values()]))
    summ = dict(kind=a.kind, lr=a.lr, seed=a.seed, max_steps=a.steps, patience=a.patience, batch_size=bs, train_seconds=train_s,
                best_checkpoint=tstate.get("best_model_checkpoint"), global_step=tstate.get("global_step"), val_mae_median_forecast=mae, log=log)
    json.dump(summ, open(os.path.join(RES, f"finetune_{tag}.json"), "w"), indent=1)
    print(f"{tag}: trained {train_s:.0f} s, stopped at step {tstate.get('global_step')}, best {tstate.get('best_model_checkpoint')}, validation MAE {mae:.4f}")
    for h in log:
        if "eval_loss" in h or "loss" in h: print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items() if k in ("step", "loss", "eval_loss")})


def cmd_test(a):
    """Evaluate ONE already-chosen fine-tuned checkpoint on the test participants (run once per condition)."""
    from chronos import Chronos2Pipeline
    S = K.load_cache(); sp = json.load(open(K.SPLIT_FILE))
    tag = f"{a.kind}_lr{a.lr:g}_seed{a.seed}" + ("" if a.steps == 400 else f"_s{a.steps}")
    pipe = Chronos2Pipeline.from_pretrained(os.path.join(RES, "ckpt", tag, "finetuned-ckpt"), device_map=a.device)
    ev = evaluate(pipe, S, sp["test"], a.kind)
    save_ev(os.path.join(RES, f"test_forecasts_{tag}.npz"), ev)
    print("saved test forecasts for", tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--device", default="cpu")
    ap.add_argument("--kind"); ap.add_argument("--steps", type=int, default=300); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--optim", default=None, help="override HF optimiser, e.g. adamw_torch if fused AdamW fails on MPS (default: library default adamw_torch_fused)")
    a = ap.parse_args(); {"prep": cmd_prep, "baselines": cmd_baselines, "finetune": cmd_finetune, "test": cmd_test}[a.cmd](a)
