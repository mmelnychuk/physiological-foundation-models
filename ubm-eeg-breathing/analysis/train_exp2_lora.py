"""Experiment 2, Stage 2a: LoRA fine-tuning of universal-brain-small for meditation (1) vs thinking (0) classification from 8-s EEG windows.
Split: splits/all70_stratified_split.json (48/11/11, zero overlap asserted).  Train on eeg_clean & resp_clean windows of the 48 training participants (5,349); model selection on validation ROC-AUC (903 windows).
LoRA r=8, alpha=16, dropout=0.05 on wq, wk, wv, wo; linear head on the channel- and patch-mean token (the E2 pooling).  BCEWithLogitsLoss with pos_weight = n_neg/n_pos (train).
AdamW lr 1e-4 (LoRA) / 1e-3 (head), weight decay 1e-2, 5% linear warmup + cosine, grad clip 1.0, batch 8, max 6 epochs, early stopping patience 2 on validation AUC.
Window order = results/exp23_features.npz (all eeg_clean windows).  Writes results/exp2_lora_best.pt, results/exp2_lora_train.json, results/exp2_lora_preds.npz (logits for train clean, val and test eeg_clean windows; NaN elsewhere).
Run from ~/fm-finetune/ubm."""
import json, math, os, time, platform, numpy as np, torch
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
T0 = time.time(); log = lambda *s: print(f"[{(time.time()-T0)/60:6.1f} min]", *s, flush=True)
EPOCHS, PATIENCE, BS, LR_L, LR_H, SEED = 6, 2, 8, 1e-4, 1e-3, 0
sp = json.load(open("splits/all70_stratified_split.json"))
for p, q in (("train", "val"), ("train", "test"), ("val", "test")): assert not set(sp[p]) & set(sp[q])
F = np.load("results/exp23_features.npz"); y = F["y"].astype(np.float32); split = F["split"]; both = F["both"]; block = F["block"]; win = F["win"]; N = len(y)
IDX = dict(train=np.where((split == "train") & both)[0], val=np.where((split == "val") & both)[0], test=np.where((split == "test") & both)[0], val_eeg=np.where(split == "val")[0], test_eeg=np.where(split == "test")[0])
need = np.zeros(N, bool); need[IDX["train"]] = True; need[IDX["val_eeg"]] = True; need[IDX["test_eeg"]] = True
X = np.zeros((N, 64, 1600), np.float16); POS = np.zeros((N, 64, 3), np.float32)
for b in dict.fromkeys(block):
    m = np.where((block == b) & need)[0]
    if not len(m): continue
    d = np.load(f"prepped_clean/{b}.npz"); X[m] = d["x"][win[m]]; POS[m] = d["pos"][win[m]]
log("windows", {k: len(v) for k, v in IDX.items()}, "loaded", int(need.sum()))
dev = torch.device("mps"); torch.manual_seed(SEED); np.random.seed(SEED)
from universal_brain import load_encoder
from peft import LoraConfig, get_peft_model
enc = load_encoder("small", device="eeg", progress=False)
for p_ in enc.parameters(): p_.requires_grad = False
pm = get_peft_model(enc, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["wq", "wk", "wv", "wo"], bias="none")).to(dev); head = torch.nn.Linear(384, 1).to(dev)
lora_p = [p_ for p_ in pm.parameters() if p_.requires_grad]; nlp = sum(p_.numel() for p_ in lora_p); log("trainable LoRA params", nlp)
npos = float(y[IDX["train"]].sum()); nneg = float(len(IDX["train"]) - npos); lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([nneg / npos], device=dev))
opt = torch.optim.AdamW([dict(params=lora_p, lr=LR_L), dict(params=head.parameters(), lr=LR_H)], weight_decay=1e-2)
spe = math.ceil(len(IDX["train"]) / BS); total = spe * EPOCHS; warm = max(1, int(0.05 * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
def fwd(j): return head(pm(x=torch.from_numpy(X[j].astype(np.float32)).to(dev), channel_positions=torch.from_numpy(POS[j]).to(dev)).reshape(len(j), 64, 16, -1).mean((1, 2))).squeeze(-1)
def predict(idx, bs=16):
    pm.eval(); out = np.zeros(len(idx), np.float32)
    with torch.no_grad():
        for i in range(0, len(idx), bs): out[i:i + bs] = fwd(idx[i:i + bs]).float().cpu().numpy()
    assert np.isfinite(out).all(); return out
def mets(idx, s): return dict(auc=float(roc_auc_score(y[idx], s)), bal_acc=float(balanced_accuracy_score(y[idx], (s > 0).astype(int))))
trsub = IDX["train"][np.random.RandomState(1).permutation(len(IDX["train"]))[:900]]
HIST = []; best = dict(val_auc=-1, epoch=0); bad = 0; step = 0; nonfinite = 0; rng = np.random.RandomState(SEED)
for ep in range(1, EPOCHS + 1):
    pm.train(); perm = rng.permutation(IDX["train"]); tl = []; te = time.time()
    for i in range(0, len(perm), BS):
        j = perm[i:i + BS]; opt.zero_grad(set_to_none=True); loss = lossf(fwd(j), torch.from_numpy(y[j]).to(dev))
        if not torch.isfinite(loss): raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        if step % 25 == 0: nonfinite += sum(1 for q in lora_p if q.grad is not None and not torch.isfinite(q.grad).all())
        gn = float(torch.nn.utils.clip_grad_norm_(lora_p + list(head.parameters()), 1.0)); opt.step(); sched.step(); step += 1; tl.append(float(loss.detach()))
        if step % 100 == 0: log(f"ep {ep} step {step}/{total} loss(last 100) {np.mean(tl[-100:]):.4f} grad_norm {gn:.3f} nonfinite_grads {nonfinite}")
    tt = time.time() - te; mv = mets(IDX["val"], predict(IDX["val"])); mt = mets(trsub, predict(trsub))
    h = dict(epoch=ep, train_loss=float(np.mean(tl)), train_subset_auc=mt["auc"], train_subset_bal_acc=mt["bal_acc"], val_auc=mv["auc"], val_bal_acc=mv["bal_acc"], train_s=round(tt, 1), epoch_s=round(time.time() - te, 1), lr_lora_end=sched.get_last_lr()[0], nonfinite_grad_tensors=nonfinite)
    HIST.append(h); log("epoch", ep, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()}))
    if mv["auc"] > best["val_auc"]:
        best = dict(val_auc=mv["auc"], epoch=ep); bad = 0
        torch.save(dict(lora={n_: p_.detach().cpu() for n_, p_ in pm.named_parameters() if p_.requires_grad}, head=head.state_dict(), epoch=ep, val_auc=mv["auc"]), "results/exp2_lora_best.pt")
    else:
        bad += 1
    json.dump(dict(history=HIST, best=best), open("results/exp2_lora_progress.json", "w"), indent=1)
    if bad >= PATIENCE: log("early stopping after epoch", ep); break
ck = torch.load("results/exp2_lora_best.pt"); named = dict(pm.named_parameters())
for n_, v in ck["lora"].items(): named[n_].data.copy_(v.to(dev))
head.load_state_dict(ck["head"]); log("loaded best epoch", ck["epoch"])
logit = np.full(N, np.nan, np.float32)
for k in ("test_eeg", "val_eeg", "train"): logit[IDX[k]] = predict(IDX[k]); log("predicted", k)
np.savez_compressed("results/exp2_lora_preds.npz", logit=logit, sub=F["sub"], task=F["task"], start=F["start"], win=win, split=split, both=both, y=y)
json.dump(dict(description=__doc__, created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), torch=torch.__version__, platform=platform.platform(), history=HIST, best=best, steps=step, steps_per_epoch=spe, warmup_steps=warm, pos_weight=nneg / npos,
               trainable_lora_params=int(nlp), head_params=385, window_counts={k: int(len(v)) for k, v in IDX.items()}, val_clean=mets(IDX["val"], logit[IDX["val"]]), test_clean_window=mets(IDX["test"], logit[IDX["test"]]),
               runtime_min=round((time.time() - T0) / 60, 2), nonfinite_grad_tensors_checked_every_25_steps=nonfinite), open("results/exp2_lora_train.json", "w"), indent=1)
log("done")
