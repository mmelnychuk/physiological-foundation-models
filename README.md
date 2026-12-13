# physiological-foundation-models

Two small, honest studies of fine-tuning open foundation models on physiological recordings (breathing, pupil size and EEG), run on an Apple MacBook Pro (M3 Pro, 18 GB) with PyTorch's Metal Performance Shaders (MPS) backend. Each study has a short paper in academic style, the code that produced every result, summary results and figures. No raw data or model weights are stored here; the scripts download the public datasets.

| Study | Paper | Folder |
|---|---|---|
| A. Forecasting pupil size with Chronos-2: does breathing help? | [PDF](chronos-pupil-breathing/paper/study_A_chronos_pupil_breathing.pdf) | [`chronos-pupil-breathing/`](chronos-pupil-breathing/README.md) |
| B. Breathing in EEG rhythms, and fine-tuning the Universal Brain Model in meditators | [PDF](ubm-eeg-breathing/paper/study_B_ubm_eeg_breathing.pdf) | [`ubm-eeg-breathing/`](ubm-eeg-breathing/README.md) |

## What was done and what was shown

### Study A: pupil forecasting with a time-series foundation model

- **What was done.** Amazon's Chronos-2 time-series foundation model was asked to forecast the next 3 seconds of resting pupil size from the previous 32 seconds, without training (zero-shot) and after Low-Rank Adaptation (LoRA) fine-tuning, with and without the breathing signal as an extra input. Data: 56 resting participants from Kluger, Gross and Keitel (2024), split by person into 40 training, 8 validation and 8 test participants. Every model was compared with simple baselines, including a linear ridge regression.
- **What was shown.** Breathing and pupil size are clearly linked (33 of 56 people above their own chance threshold). Fine-tuning improved Chronos-2 for every test participant, but a simple linear model was at least as good, and adding breathing did not improve forecasts for people the model had not seen.
- **Way forward.** Model each person's own breathing–pupil timing (personalised fine-tuning or calibration), use longer contexts, and test longer forecast horizons.

### Study B: breathing, EEG and a brain foundation model

- **Classical coupling.** *Done:* measured how the power of each EEG rhythm rises and falls across the breath at all 64 electrodes in 70 participants (54 meditators, 16 controls; OpenNeuro ds003969), after careful artefact cleaning, with and without a surface Laplacian. *Shown:* fast rhythms (beta, gamma) are modulated most consistently over the top of the head, early in exhalation, and this survives the Laplacian; slower rhythms show weaker, mainly posterior effects. Muscle activity cannot be fully excluded.
- **Experiment 1: reading the breathing phase from EEG.** *Done:* trained models to predict the breathing phase every half-second from the EEG of new people, comparing Meta's Universal Brain Model (frozen and LoRA fine-tuned) with classical baselines. *Shown:* all models were very weak; only the frozen foundation model with a simple linear read-out beat a constant guess, and fine-tuning did not help.
- **Experiment 2: meditation versus thinking from EEG.** *Done:* classified meditation and active-thinking periods from EEG in new people. *Shown:* no EEG model did this reliably, and fine-tuning over-fitted to the training participants.
- **Experiment 3: the role of breathing.** *Done:* classified the same periods from breathing features, over short windows and whole blocks, and combined breathing with EEG. *Shown:* breathing during meditation is slower, deeper and more regular, and whole-block breathing was the best classifier, but not significantly better than short windows; adding EEG added nothing.
- **Way forward.** Personalised fine-tuning, subject-adaptive normalisation, longer context windows, respiration-aware pretraining, using the coupling map as a prior, repeating analyses over several splits and seeds, larger datasets, and recording pupil, EEG and breathing together.

### The overall lesson

Fine-tuning foundation models on physiological data is practical on a laptop and does change the models, but in both studies simple baselines were as good or better, and breathing information that is clearly present in the signals was not exploited by models trained across many people. Reporting simple baselines and testing on people the model has not seen were essential to reach that conclusion. All results come from single participant splits with small test sets (8 and 11 people), so they should be read as careful pilot studies, not definitive findings.

## How to reproduce

Each folder's README lists the exact commands. In outline:

```bash
git clone https://github.com/mmelnychuk/physiological-foundation-models
cd physiological-foundation-models

# Study A
cd chronos-pupil-breathing
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python download_kluger.py          # public data from OSF (not stored in this repository)
# ... then the analysis commands in chronos-pupil-breathing/README.md

# Study B
cd ../ubm-eeg-breathing
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python get_participants.py         # public participants table; EEG blocks are downloaded by the cleaning script
# ... then the analysis commands in ubm-eeg-breathing/README.md
```

The PDFs are built with `reportlab` (no LaTeX needed): `python chronos-pupil-breathing/paper/make_study_A_pdf.py` and `python ubm-eeg-breathing/paper/make_study_B_pdf.py`, from the repository root. The shared layout code is in `paper_tools/`.

## Data, licences and credits

- No third-party raw physiological data, derived signal arrays or model checkpoints are committed (see `.gitignore`). Study A data: Kluger, Gross and Keitel (2024), https://osf.io/ysb3g. Study B data: Delorme and Braboszcz (2021), OpenNeuro ds003969 (CC0).
- Models: Chronos-2 (Amazon, Apache-2.0); Universal Brain Model (Meta FAIR; code MIT, weights CC BY-NC 4.0).
- Code, figures and papers in this repository are released under the MIT License (see [`LICENSE`](LICENSE)).
- Study design, scientific decisions and interpretation are by Michael Melnychuk; an AI coding assistant helped write and run the code and draft the documents under his direction.
