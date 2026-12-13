# Forecasting resting pupil size with Chronos-2: does breathing help?

**Paper (PDF):** [`paper/study_A_chronos_pupil_breathing.pdf`](paper/study_A_chronos_pupil_breathing.pdf) (source: `paper/make_study_A_pdf.py`)

This repository contains a small, self-contained study of time-series foundation-model fine-tuning on physiological data. It asks two questions:

1. Can Low-Rank Adaptation (LoRA) fine-tuning of Amazon Chronos-2 forecast the next 3 seconds of resting pupil size from the preceding 32 seconds?
2. Does adding the concurrent respiration (breathing) signal as a past covariate improve those forecasts for participants the model has not seen?

The short answer is that LoRA fine-tuning clearly improves on zero-shot Chronos-2, but a plain linear ridge regression on the pupil's own recent past is still at least as good, and adding breathing did not improve forecasts for unseen participants. The details and the numbers are below. Nothing here should be read as a claim that pupil size predicts the underlying arousal chemistry; pupil size is only an indirect and noisy index of it.

## Data

The data are the resting-state recordings of Kluger, Gross and Keitel (2024), "A Dynamic Link between Respiration and Arousal", *Journal of Neuroscience* 44(47), e1173242024, https://doi.org/10.1523/JNEUROSCI.1173-24.2024. The authors shared the data and analysis scripts publicly on the Open Science Framework: https://osf.io/ysb3g (file `preproc_rest.zip`).

- 56 participants, 5 minutes of resting fixation each, recorded in a magnetoencephalography laboratory (so the luminance was constant and no luminance correction was applied).
- Breathing from a BIOPAC chest belt; pupil from an EyeLink 1000 Plus (right eye, pupil area), both sampled at 600 Hz and preprocessed by the authors.
- This study uses the authors' blink- and outlier-interpolated pupil (`eyepupil_int`) and their respiration channel (`respir`).

**The data are not redistributed here.** The OSF page states no licence, so this repository only provides a download script (`download_kluger.py`) and participant identifiers (`splits/kluger_split.json`). Please cite the paper and link the OSF project if you use the data.

## Method

**Split by participant.** A fixed seed (`numpy.random.default_rng(20261211)`) shuffles the 56 participant identifiers: 40 training, 8 validation, 8 test. No participant appears in more than one set. The test set was scored once per model, after all choices were fixed.

**Preprocessing.** Both signals are filtered with a causal (forward-only) second-order Butterworth band-pass from 0.1 to 1 Hz at 600 Hz, then averaged over exact 62.5 ms blocks to 16 Hz. The first 20 seconds of each recording are dropped to remove the filter start-up transient, leaving 280 seconds (4480 samples) per participant. Each signal is z-scored per participant using that participant's own mean and standard deviation over the whole usable recording. This uses one scalar per participant and signal that includes the forecast period. Chronos-2 rescales every context window itself, and re-scaling with statistics from the first 60 seconds only changed zero-shot Chronos-2 improvements by 0.00 percentage points per participant; the linear baseline changed by 1.9 points on average (at most 5.0). See `results/scaling_check.json`.

**Task.** Forecast the next 3 seconds (48 samples at 16 Hz) of pupil size from the previous 32 seconds (512 samples). The horizon is about one breathing cycle. Evaluation windows start every 2 seconds: 123 windows per participant, 984 per set of 8 participants. Windows overlap heavily, so the unit of analysis for the paired tests is the participant, not the window.

**Metric.** Mean absolute error (MAE) of the median forecast, in z-score units (lower is better). "Improvement over persistence" is 1 − MAE(model) / MAE(persistence), in percent (higher is better). Persistence repeats the last observed pupil value.

**Models.**

| Model | Description |
|---|---|
| Persistence | Last observed pupil value, held for 3 seconds |
| Predict zero | Predicts the participant's mean (the band-passed signal has mean zero); a reference added because persistence is a weak baseline here |
| Zero-shot Chronos-2 | Pretrained `amazon/chronos-2`, pupil only, with breathing, and with breathing circularly shifted by a third of the recording (a control that keeps the breathing statistics but destroys its timing relative to the pupil) |
| LoRA fine-tuned Chronos-2 | LoRA rank 8, alpha 16, learning rate 1e-4, 16 training windows per step, one seed; validation every 50 steps, early stopping with patience 3, best checkpoint kept |
| Linear ridge regression | Multi-output ridge on the 512 lagged samples of pupil and/or breathing; ridge penalty chosen on the validation participants only |

Two LoRA budgets were run: 400 steps on a Linux CPU, and 1,000 steps on an Apple MacBook Pro (M3 Pro, 18 GB) using PyTorch's Metal Performance Shaders (MPS) backend.

## Results

### 1. Breathing–pupil phase locking is present, with a mean offset of about a quarter cycle

Phase-locking value (PLV) between breathing and pupil was computed at each participant's own breathing frequency (band-pass ±0.05 Hz around it, zero-phase, Hilbert phase) for all 56 participants.

- 33 of 56 participants exceed their own 95th percentile of 500 time-shifted-breathing surrogates (about 2.8 expected by chance).
- Group mean PLV is 0.399, against 0.177 for shifted breathing (shuffled 95th percentile 0.196, p = 0.0002).
- Circular mean phase offset (phase of pupil minus phase of breathing): **+97°** (95% bootstrap confidence interval +57° to +124°), resultant length R = 0.32, Rayleigh p = 0.0029.
- Sign convention: a negative offset means the pupil lags breathing; a positive offset means the pupil leads. This was checked on synthetic data. Phase is defined only modulo 360°, so "+97°, pupil leads" describes the same relationship as "263°, pupil lags". The polarity of the breathing belt (voltage up meaning inhale or exhale) was not verified; an inverted polarity would shift every offset by 180°.
- The individual offsets scatter widely (R = 0.32), so the mean offset is not a description of every participant.
- An earlier coherence analysis (29 of 56 participants above their own threshold) agrees with the PLV across participants (r = 0.84). A check excluding blink and interpolated windows was deferred, so coupling is reported here as a description of these data, not as a tested claim that blinks play no role.

![Phase locking](figs/kluger_phase_locking.png)

### 2. Forecasting on the 8 held-out test participants

All numbers are read from `results/metrics_mac1000.json`, `results/metrics.json` and `results/linear_ridge.json`.

| Model | Test MAE (z-score units) | Improvement over persistence |
|---|---|---|
| Persistence (last value) | 0.9763 | 0% |
| Predict zero (participant mean) | 0.7542 | +22.7% |
| Zero-shot Chronos-2, pupil only | 0.6181 | +36.7% |
| Zero-shot Chronos-2, + breathing | 0.6226 | +36.2% |
| Zero-shot Chronos-2, + shifted breathing | 0.6190 | +36.6% |
| LoRA 400 steps (CPU), pupil only | 0.5222 | +46.5% |
| LoRA 400 steps (CPU), + breathing | 0.5226 | +46.5% |
| LoRA 400 steps (CPU), + shifted breathing | 0.5220 | +46.5% |
| LoRA 1,000 steps (Mac MPS), pupil only | 0.5074 | +48.0% |
| LoRA 1,000 steps (Mac MPS), + breathing | 0.5065 | +48.1% |
| LoRA 1,000 steps (Mac MPS), + shifted breathing | 0.5087 | +47.9% |
| Linear ridge, pupil only | 0.4804 | +50.8% |
| Linear ridge, breathing only | 0.7542 | +22.7% |
| Linear ridge, pupil + breathing | 0.4844 | +50.4% |
| Linear ridge, pupil + shifted breathing | 0.4838 | +50.4% |

![Forecast comparison](figs/kluger_forecast_1000.png)

**What the table shows.**

- **Fine-tuning helps Chronos-2.** LoRA (1,000 steps, pupil only) lowers test MAE from 0.6181 to 0.5074 relative to zero-shot, better in 8 of 8 test participants (sign-flip p = 0.008). Going from 400 to 1,000 steps helped further (0.5222 to 0.5074, better in 8 of 8, p = 0.008).
- **Linear ridge regression is still at least as good as LoRA.** Ridge on the pupil alone (MAE 0.4804) beat the 1,000-step LoRA pupil-only model (0.5074) in 7 of 8 unseen test participants (mean difference 0.0270 MAE, sign-flip p = 0.078). With breathing included, ridge beat LoRA by 0.0221 (7 of 8, p = 0.164). The gap narrowed from the 400-step runs, but on this task LoRA did not beat a one-line linear model. With 8 test participants and one seed, "slightly worse than linear" is the fair description; LoRA is certainly not better.
- **Breathing did not improve forecasts for unseen participants.** For 1,000-step LoRA, adding breathing changed test MAE by −0.0009 relative to pupil only (breathing better in 3 of 8 participants, p = 0.91), and by −0.0023 relative to shifted breathing (4 of 8, p = 0.52). For ridge, adding breathing made the test MAE worse by 0.0040 (better in 2 of 8, p = 0.21). Ridge using breathing alone (0.7542) is identical to predicting zero. Zero-shot Chronos-2 with breathing (0.6226) was slightly worse than pupil only (0.6181).
- **Validation and test disagree about breathing.** On the 8 validation participants, true breathing improved LoRA over shifted breathing (1,000 steps: better in 8 of 8, p = 0.008; 400 steps: also 8 of 8). This did not appear on the test participants. Both validation comparisons use the same 8 people, and only the test set is unseen-participant evidence, which is null.
- **Why breathing might not help a pooled model even though coupling is strong.** The phase offset differs between participants (R = 0.32), so a single model trained across 40 people may average offsets that partly cancel. A per-participant fit has not been tried.

![Example forecasts](figs/kluger_forecast_traces.png)

The trace figure shows four test windows (two from clean recordings, two from more interpolated ones), chosen as each participant's median-error window rather than by hand. Single windows do not always mirror the averages.

### Validation results (8 validation participants)

| Model | Validation MAE | Improvement over persistence |
|---|---|---|
| Persistence | 1.0245 | 0% |
| Zero-shot, pupil only | 0.6481 | +36.7% |
| LoRA 1,000 steps, pupil only | 0.5502 | +46.3% |
| LoRA 1,000 steps, + breathing | 0.5389 | +47.4% |
| LoRA 1,000 steps, + shifted breathing | 0.5526 | +46.1% |
| Linear ridge, pupil only | 0.5156 | +49.7% |

Validation loss curves for the LoRA runs are in `figs/kluger_val_curves_1000.png`. The pupil-only 1,000-step run stopped early at step 950 (best checkpoint at step 800); the two runs with a covariate ran all 1,000 steps (best checkpoint at step 950).

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python download_kluger.py                      # fetches preproc_rest.zip from OSF into data/kluger/ (about 400 MB)
python analysis/kluger_forecast.py prep        # builds the 16 Hz cache in data/kluger/derived/ (git-ignored)

python analysis/kluger_group.py                # coherence analysis; writes analysis/kluger_group.json (needed by kluger_plv.py)
python analysis/kluger_plv.py                  # phase-locking analysis and figs/kluger_phase_locking.png

python analysis/kluger_forecast.py baselines --device cpu     # zero-shot Chronos-2 (use --device mps on a Mac)
python analysis/kluger_linear.py               # linear ridge baselines

# LoRA fine-tuning, 1,000 steps. Repeat with --kind res and --kind shuf.
python analysis/kluger_forecast.py finetune --kind none --lr 1e-4 --steps 1000 --device mps
python analysis/kluger_forecast.py test     --kind none --lr 1e-4 --steps 1000 --device mps

python analysis/kluger_report.py               # metrics for the zero-shot, 400-step and linear runs
python analysis/kluger_mac_figure.py           # comparison figure and validation curves
python analysis/kluger_traces.py               # example forecast traces
python analysis/kluger_scaling_check.py        # z-scoring sensitivity check
```

Notes on reproduction:

- `kluger_forecast.py` refuses to run LoRA if `peft` is missing, because Chronos-2 would otherwise silently fall back to full fine-tuning.
- Use `--steps 400` for the 400-step runs. Add `--device cpu` on machines without a GPU.
- The Mac commands were run with `PYTORCH_ENABLE_MPS_FALLBACK=1`. The fused AdamW optimiser worked on MPS without changes. MPS fine-tuning took about 240 seconds for the pupil-only 1,000-step run and about 435 seconds for each run with a covariate.
- `analysis/kluger_mac_figure.py` expects the 1,000-step outputs under `results/mac_1000/`, which are not included here (they contain forecast arrays). It cannot be rerun from this repository alone; the summary numbers are in `results/metrics_mac1000.json`.
- The JSON summaries written by `finetune` report the step of the best checkpoint, not the final step.
- Trained weights are not included. Retrain with the commands above.

## Limitations

- One seed per LoRA condition, 8 test participants, and heavily overlapping windows. Differences below about 1 percentage point of improvement are within noise.
- Pupil interpolation by the authors uses samples after each gap, so interpolated target values are not strictly causal. Two test participants (2214, 3064) are heavily interpolated.
- Persistence is a weak reference at a 3-second horizon, because the last value is often at the wrong phase of the breathing cycle; predicting zero already beats it by 22.7%.
- The recordings are resting fixation at constant luminance. Results may differ for tasks or for video viewing.

## Repository contents

```
analysis/     scripts (preprocessing, split loading, models, metrics, figures)
splits/       participant split (identifiers only)
results/      summary JSON and text files (no forecast arrays, no checkpoints)
figs/         figures
paper/        the PDF write-up and the script that builds it
download_kluger.py   fetches the public data from OSF
```

## Licence and attribution

The code and figures in this repository are released under the MIT License (see [`LICENSE`](../LICENSE)). The Kluger, Gross and Keitel data remain the authors' and are not included. Please cite:

> Kluger, D. S., Gross, J., & Keitel, C. (2024). A dynamic link between respiration and arousal. *Journal of Neuroscience*, 44(47), e1173242024. https://doi.org/10.1523/JNEUROSCI.1173-24.2024. Data: https://osf.io/ysb3g

Chronos-2 is released by Amazon under the Apache-2.0 licence.
