"""Experiment 1 (all 70 clean participants): cross-subject decoding of the 0.5-s breathing phase (sin phi, cos phi) from ICA-cleaned 64-channel EEG.
Split: splits/all70_stratified_split.json (48/11/11 participants, stratified by meditator/control, zero overlap asserted).
Train / validation: eeg_clean & resp_clean windows only.  Test: all windows of the 11 test participants are predicted; primary metric on eeg_clean & resp_clean.
Models: K constant (train mean); A1 time-domain ridge (per-patch per-channel mean, SD; 128 f); A2 = A1 with patches t-2..t+2 (640 f);
A3 spectral ridge (per-patch log band power, 1-s Hann window centred on the patch, bands 1-3/3-7/8-13/13-30/30-40 Hz; 320 f) and A3c (5-patch context, 1600 f);
B frozen universal-brain-small, channel-mean token per patch (384 d) + ridge; C LoRA (r=8, alpha=16 on wq,wk,wv,wo) + linear head, AdamW, warmup+cosine, clip 1.0,
best epoch by validation mean cosine, early stopping (patience 3).  Ridge features standardised on train only; alpha chosen on validation mean cosine.
Writes results/exp1_all70_preds.npz, results/exp1_all70_train.json, results/exp1_all70_lora_best.pt.  Run from ~/fm-finetune/ubm."""
import argparse, json, math, os, time, platform
import numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--patience", type=int, default=3); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr_lora", type=float, default=1e-4); ap.add_argument("--lr_head", type=float, default=1e-3); ap.add_argument("--skip_lora", action="store_true"); ap.add_argument("--max_train", type=int, default=0)
a = ap.parse_args(); T0 = time.time(); TIM = {}; SEED = 0; os.makedirs("results", exist_ok=True)
log = lambda *s: print(f"[{(time.time()-T0)/60:6.1f} min]", *s, flush=True)
TASKS = ["med1breath", "med2", "think1", "think2"]; C, T, D = 64, 16, 384
sp = json.load(open("splits/all70_stratified_split.json")); subs = {s: k for k in ("train", "val", "test") for s in sp[k]}
for p, q in (("train", "val"), ("train", "test"), ("val", "test")): assert not set(sp[p]) & set(sp[q]), f"participant overlap {p}/{q}"
assert len(subs) == 70 and len(sp["train"]) == 48 and len(sp["val"]) == 11 and len(sp["test"]) == 11
X, POS, SC, CLEAN, M = [], [], [], [], dict(sub=[], task=[], split=[], start=[], win=[])
for s in sorted(subs):
    for t in TASKS:
        f = f"prepped_clean/{s}_{t}.npz"
        if not os.path.exists(f): continue
        d = np.load(f)
        if "resp_clean" not in d.files: continue
        cl = d["eeg_clean"].astype(bool) & d["resp_clean"].astype(bool); keep = np.arange(len(cl)) if subs[s] == "test" else np.where(cl)[0]
        if not len(keep): continue
        X.append(d["x"][keep]); POS.append(d["pos"][keep]); SC.append(d["phase_sc"][keep]); CLEAN.append(cl[keep])
        n = len(keep); M["sub"] += [s] * n; M["task"] += [t] * n; M["split"] += [subs[s]] * n; M["start"] += d["starts_s"][keep].tolist(); M["win"] += keep.tolist()
X = np.concatenate(X); POS = np.concatenate(POS); SC = np.concatenate(SC).astype(np.float32); CLEAN = np.concatenate(CLEAN); M = {k: np.array(v) for k, v in M.items()}; N = len(X)
M["block"] = np.array([f"{s}_{t}" for s, t in zip(M["sub"], M["task"])]); assert np.isfinite(SC).all() and X.dtype == np.float16
sel = lambda split, clean: np.where((M["split"] == split) & (CLEAN if clean else True))[0]
IDX = dict(train=sel("train", True), val=sel("val", True), test_clean=sel("test", True), test_all=sel("test", False))
if a.max_train: IDX["train"] = IDX["train"][np.random.RandomState(0).permutation(len(IDX["train"]))[:a.max_train]]
counts = {k: int(len(v)) for k, v in IDX.items()}; log("windows", counts, "X", X.shape, f"{X.nbytes/1e9:.2f} GB")
ANG = np.arctan2(SC[..., 0], SC[..., 1])
def metrics(pred, idx):
    pa = np.arctan2(pred[..., 0], pred[..., 1]); dl = np.angle(np.exp(1j * (pa - ANG[idx])))
    return dict(mean_cos=float(np.cos(dl).mean()), mean_abs_err_deg=float(np.degrees(np.abs(dl)).mean()), n_patches=int(dl.size))
from sklearn.linear_model import Ridge
def ctx(F, k=2):
    P = np.pad(F, ((0, 0), (k, k), (0, 0)), mode="edge"); return np.concatenate([P[:, j:j + T] for j in range(2 * k + 1)], -1)
ALPHAS = [1e-1, 1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]
def ridge_probe(F, name):
    tr = IDX["train"]; mu = F[tr].reshape(-1, F.shape[-1]).mean(0); sd = F[tr].reshape(-1, F.shape[-1]).std(0) + 1e-8; F = ((F - mu) / sd).astype(np.float32)
    Ft = lambda i: F[i].reshape(-1, F.shape[-1]); best = None; curve = {}
    for al in ALPHAS:
        r = Ridge(alpha=al).fit(Ft(tr), SC[tr].reshape(-1, 2)); pv = r.predict(Ft(IDX["val"])).reshape(-1, T, 2).astype(np.float32); m = metrics(pv, IDX["val"]); curve[str(al)] = m["mean_cos"]
        if best is None or m["mean_cos"] > best[0]: best = (m["mean_cos"], al, r)
    pred = best[2].predict(Ft(np.arange(N))).reshape(N, T, 2).astype(np.float32)
    log(name, "features", F.shape[-1], "best alpha", best[1], "val cos", round(best[0], 4)); return pred, dict(alpha=best[1], val_cos_by_alpha=curve, n_features=int(F.shape[-1]), val_mean_cos=best[0])
PRED = {}; INFO = {}; t0 = time.time()
mu = SC[IDX["train"]].reshape(-1, 2).mean(0); PRED["K_constant"] = np.broadcast_to(mu, (N, T, 2)).astype(np.float32).copy(); INFO["K_constant"] = dict(train_mean_sin_cos=mu.tolist(), val_mean_cos=metrics(PRED["K_constant"][IDX["val"]], IDX["val"])["mean_cos"])
FA = np.zeros((N, T, 2 * C), np.float32)
for i in range(0, N, 256):
    xb = X[i:i + 256].astype(np.float32).reshape(-1, C, T, 100); FA[i:i + 256] = np.concatenate([xb.mean(-1), xb.std(-1)], 1).transpose(0, 2, 1)
PRED["A1_time_ridge"], INFO["A1_time_ridge"] = ridge_probe(FA, "A1"); PRED["A2_time_ridge_ctx5"], INFO["A2_time_ridge_ctx5"] = ridge_probe(ctx(FA), "A2"); del FA
FS = 200; BANDS = [(1, 3), (3, 7), (8, 13), (13, 30), (30, 40)]; fr = np.fft.rfftfreq(FS, 1 / FS); BM = [(fr >= lo) & (fr <= hi) for lo, hi in BANDS]; HW = np.hanning(FS).astype(np.float32)
st = np.clip(np.arange(T) * 100 + 50 - 100, 0, 1600 - FS); FB = np.zeros((N, T, 5 * C), np.float32)
for i in range(0, N, 128):
    xb = X[i:i + 128].astype(np.float32); seg = np.stack([xb[:, :, s:s + FS] for s in st], 2); seg = (seg - seg.mean(-1, keepdims=True)) * HW   # (b, C, T, FS)
    P = np.abs(np.fft.rfft(seg, axis=-1)) ** 2; FB[i:i + 128] = np.concatenate([np.log(P[..., m].mean(-1) + 1e-12) for m in BM], 1).transpose(0, 2, 1)   # band-major
INFO["A3_spectral_definition"] = dict(window="1-s Hann centred on each 0.5-s patch (clipped at 8-s window edges)", fs=FS, bands_hz=BANDS, features="log mean power per band per channel, band-major")
PRED["A3_spectral_ridge"], INFO["A3_spectral_ridge"] = ridge_probe(FB, "A3"); PRED["A3c_spectral_ridge_ctx5"], INFO["A3c_spectral_ridge_ctx5"] = ridge_probe(ctx(FB), "A3c"); del FB
TIM["ridge_s"] = round(time.time() - t0, 1)
dev = torch.device("mps"); torch.manual_seed(SEED); np.random.seed(SEED)
from universal_brain import load_encoder
def tok2ct(tok): return tok.reshape(tok.shape[0], C, T, -1)
def batch(idx): return torch.from_numpy(X[idx].astype(np.float32)).to(dev), torch.from_numpy(POS[idx].astype(np.float32)).to(dev)
t0 = time.time(); enc = load_encoder("small", device="eeg", progress=False).to(dev).eval(); Z = np.zeros((N, T, D), np.float32)
with torch.no_grad():
    for i in range(0, N, 16):
        idx = np.arange(i, min(i + 16, N)); x, p = batch(idx); Z[idx] = tok2ct(enc(x=x, channel_positions=p)).mean(1).float().cpu().numpy()
        if (i // 16) % 100 == 0: log("frozen embeddings", i, "/", N)
assert np.isfinite(Z).all(); del enc; torch.mps.empty_cache(); TIM["frozen_embedding_s"] = round(time.time() - t0, 1)
PRED["B_frozen_ubm_ridge"], INFO["B_frozen_ubm_ridge"] = ridge_probe(Z, "B"); del Z
def save(lora_info):
    np.savez_compressed("results/exp1_all70_preds.npz", **PRED, sc=SC, clean=CLEAN, sub=M["sub"], task=M["task"], split=M["split"], start=M["start"], win=M["win"])
    meta = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), torch=torch.__version__, platform=platform.platform(), seed=SEED, args=vars(a), window_counts=counts, split_file="splits/all70_stratified_split.json",
                timing=TIM, runtime_min=round((time.time() - T0) / 60, 2))
    json.dump(dict(meta=meta, model_info=INFO, lora=lora_info), open("results/exp1_all70_train.json", "w"), indent=1)
save({}); log("classical + frozen done; saved")
if not a.skip_lora:
    from peft import LoraConfig, get_peft_model
    t0 = time.time(); torch.manual_seed(SEED); np.random.seed(SEED)
    enc = load_encoder("small", device="eeg", progress=False)
    for p_ in enc.parameters(): p_.requires_grad = False
    pm = get_peft_model(enc, LoraConfig(r=8, lora_alpha=16, target_modules=["wq", "wk", "wv", "wo"], bias="none")).to(dev); head = torch.nn.Linear(D, 2).to(dev)
    lora_p = [p_ for n_, p_ in pm.named_parameters() if p_.requires_grad]; nlp = sum(p_.numel() for p_ in lora_p)
    opt = torch.optim.AdamW([dict(params=lora_p, lr=a.lr_lora), dict(params=head.parameters(), lr=a.lr_head)], weight_decay=0.01)
    spe = math.ceil(len(IDX["train"]) / a.bs); total = spe * a.epochs; warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    def predict(idx, bs=16):
        pm.eval(); out = np.zeros((len(idx), T, 2), np.float32)
        with torch.no_grad():
            for i in range(0, len(idx), bs):
                j = idx[i:i + bs]; x, p = batch(j); out[i:i + len(j)] = head(tok2ct(pm(x=x, channel_positions=p)).mean(1)).float().cpu().numpy()
        assert np.isfinite(out).all(), "non-finite predictions"; return out
    HIST = []; best = dict(val_cos=-9, epoch=-1); rng = np.random.RandomState(SEED); nonfinite = 0; step = 0; bad = 0
    trsub = IDX["train"][np.random.RandomState(1).permutation(len(IDX["train"]))[:900]]   # fixed subset to monitor train cosine
    for ep in range(1, a.epochs + 1):
        pm.train(); perm = rng.permutation(IDX["train"]); tl = []; te = time.time()
        for i in range(0, len(perm), a.bs):
            j = perm[i:i + a.bs]; x, p = batch(j); y = torch.from_numpy(SC[j]).to(dev); opt.zero_grad(set_to_none=True)
            loss = ((head(tok2ct(pm(x=x, channel_positions=p)).mean(1)) - y) ** 2).mean()
            if not torch.isfinite(loss): raise RuntimeError(f"non-finite loss at step {step}")
            loss.backward()
            if step % 25 == 0: nonfinite += sum(1 for q in lora_p if q.grad is not None and not torch.isfinite(q.grad).all())
            gn = torch.nn.utils.clip_grad_norm_(lora_p + list(head.parameters()), 1.0); opt.step(); sched.step(); step += 1; tl.append(float(loss))
            if step % 200 == 0: log(f"ep {ep} step {step}/{total} loss(avg last 200) {np.mean(tl[-200:]):.4f} grad_norm {float(gn):.3f}")
        tt = time.time() - te; pv = predict(IDX["val"]); mv = metrics(pv, IDX["val"]); mt = metrics(predict(trsub), trsub)
        h = dict(epoch=ep, train_loss=float(np.mean(tl)), train_subset_mean_cos=mt["mean_cos"], val_mean_cos=mv["mean_cos"], val_mean_abs_err_deg=mv["mean_abs_err_deg"], train_s=round(tt, 1), epoch_s=round(time.time() - te, 1), lr_lora_end=sched.get_last_lr()[0], nonfinite_grad_tensors=int(nonfinite))
        HIST.append(h); log("epoch", ep, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()}))
        if mv["mean_cos"] > best["val_cos"]:
            best = dict(val_cos=mv["mean_cos"], epoch=ep); bad = 0
            torch.save(dict(lora={n_: p_.detach().cpu() for n_, p_ in pm.named_parameters() if p_.requires_grad}, head=head.state_dict(), epoch=ep, val_mean_cos=mv["mean_cos"], config=vars(a)), "results/exp1_all70_lora_best.pt")
        else:
            bad += 1
            if bad >= a.patience: log("early stopping after epoch", ep); break
        json.dump(dict(history=HIST, best=best), open("results/exp1_all70_lora_progress.json", "w"), indent=1)
    ck = torch.load("results/exp1_all70_lora_best.pt"); named = dict(pm.named_parameters())
    for n_, v in ck["lora"].items(): named[n_].data.copy_(v.to(dev))
    head.load_state_dict(ck["head"]); log("loaded best epoch", ck["epoch"])
    pred = np.full((N, T, 2), np.nan, np.float32)
    for k in ("val", "test_all"): pred[IDX[k]] = predict(IDX[k])
    PRED["C_lora_ubm"] = pred; TIM["lora_s"] = round(time.time() - t0, 1)
    save(dict(best_epoch=ck["epoch"], best_val_mean_cos=ck["val_mean_cos"], history=HIST, steps=step, steps_per_epoch=spe, max_epochs=a.epochs, patience=a.patience, trainable_lora_params=int(nlp), head_params=D * 2 + 2,
              grad_clip=1.0, weight_decay=0.01, warmup_steps=warm, lr_lora=a.lr_lora, lr_head=a.lr_head, batch_size=a.bs, precision="float32", device="mps", nonfinite_grad_tensors_checked_every_25_steps=int(nonfinite),
              note="train predictions for C are not stored (only val and test); train cosine monitored on a fixed random subset of 900 training windows"))
log("done")
