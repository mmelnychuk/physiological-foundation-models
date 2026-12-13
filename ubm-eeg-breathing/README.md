# Breathing and EEG in meditators: respiratory coupling and fine-tuning the Universal Brain Model

**Paper (PDF):** [`paper/study_B_ubm_eeg_breathing.pdf`](paper/study_B_ubm_eeg_breathing.pdf) (source: `paper/make_study_B_pdf.py`)

This folder contains the code, summary results and figures for a study of how breathing is reflected in scalp electroencephalography (EEG), and of whether an openly released brain foundation model, Meta's Universal Brain Model, can use that information after Low-Rank Adaptation (LoRA) fine-tuning on a laptop.

## In brief

- **Data.** OpenNeuro ds003969, "Meditation vs thinking task" (Delorme and Braboszcz, 2021; described in Braboszcz et al., 2017, *PLOS ONE*). Eyes-closed meditation and active-thinking blocks, 64 BioSemi EEG electrodes and a respiration belt. 74 participants have a breathing channel; the 70 with at least 150 seconds of clean EEG and clean breathing were analysed (54 meditators, 16 controls).
- **Cleaning.** The EEG cleaning of Melnychuk et al. (2021, *Brain Sciences*): notch filtering, extended Infomax independent component analysis on 1–100 Hz data, ICLabel rejection of eye, muscle, heart, line and channel-noise components (probability at least 0.7), 1–40 Hz, bad-channel interpolation, average reference.
- **Classical coupling.** A sinusoid of EEG power against breathing phase at all 64 electrodes, tested against 2,000 circular shifts with false-discovery-rate correction. Beta and gamma power were modulated most consistently across people over a central crown around Cz, peaking early in exhalation (about +61° and +66°), and this survived a true-unit surface Laplacian (crown-to-edge ratio for beta 1.74 → 2.40). Theta and alpha effects were weaker and mainly posterior. An isolated alpha spot at F7 under the Laplacian is treated as a probable edge or muscle artefact.
- **Experiment 1 (breathing phase from EEG).** All models were weak (mean phase error about 81°, against 90° for guessing). Only the frozen Universal Brain Model with a ridge read-out beat a constant guess (+0.0082 cosine per participant, p = 0.0075). LoRA did not beat the best classical baseline (p = 0.80).
- **Experiment 2 (meditation versus thinking from EEG).** No EEG model was reliable on held-out participants (participant-level area under the curve 0.59–0.61). LoRA over-fitted (training 0.93, validation 0.558, test window-level 0.432).
- **Experiment 3 (breathing).** Breathing in meditation was slower, deeper and more regular. Whole-block breathing gave the best block-level area under the curve (0.723), but not significantly better than 8-second windows (p = 0.30). EEG added nothing: the fusion weight chosen on validation was 0.00.
- **Open question.** Inter-breath-interval standard deviation was higher in meditation while the interquartile range of instantaneous breathing frequency was lower; this is unresolved.

All results come from one participant split (48 training / 11 validation / 11 test), one LoRA configuration and one seed; most p-values are uncorrected. Details and limitations are in the PDF.

## Repository layout

```
analysis/     all scripts that produced the results (see the order below)
results/      summary JSON and Markdown tables only (no signal arrays, no checkpoints)
figs/         figures used in the paper
splits/       participant splits (identifiers only)
paper/        the PDF and the script that builds it
get_participants.py   downloads the public participants table
requirements.txt      package versions used on the Mac (Python 3.12)
```

Not included, and git-ignored: the EEG recordings, the cleaned arrays (`prepped_clean/`, about 4 GB), the true-unit Laplacian features (`csd_uv_features/`, about 1.8 GB), cached model embeddings, LoRA checkpoints and the 8 MB four-region result file. Everything can be regenerated from the public data.

## Reproducing

Run every command from this folder (`ubm-eeg-breathing/`). The scripts read and write `results/`, `splits/`, `figs/` and `prepped_clean/` relative to it. The full pipeline needs about 15 GB of free disk space while it runs (each raw recording is deleted after use) and several hours on an Apple M3 Pro.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python get_participants.py                          # splits/participants_ds003969.tsv (public, CC0)

# 1. Clean every block that has a breathing channel (downloads each .bdf from OpenNeuro, then deletes it)
python analysis/run_prep_clean_all74.py --workers 4  # -> prepped_clean/*.npz (git-ignored)
python analysis/qc_all74.py                         # quality-control summary

# 2. Classical breathing-EEG coupling
for r in fz fz_cluster acc_midline global64; do python analysis/fz_rois_128hz_01s_all74.py $r; done   # four regions of interest
python analysis/merge_rois_all74.py                 # results/fz_rois_128hz_01s_all74.json (about 8 MB, git-ignored)
python analysis/coupling_group_regression_all74.py  # meditators vs controls, years of practice
python analysis/make_tables_all74.py                # results/summary_tables_all74.md
python analysis/topo_all64_sinusoid_all74.py        # all 64 electrodes, average reference
python analysis/fig_topo_all64_all74.py
python analysis/topo_all64_csd_sinusoid_all74.py    # approximate Laplacian on scaled input (superseded, kept for the comparison)
python analysis/run_uv_csd_features.py --workers 4  # re-cleans in microvolts and computes the true-unit Laplacian features
MODE=csd python analysis/topo_all64_uv_csd_sinusoid_all74.py
MODE=ar  python analysis/topo_all64_uv_csd_sinusoid_all74.py
python analysis/fig_topo_all64_uv_csd_all74.py
python analysis/compare_csd_three_way.py

# 3. Split, then Experiment 1 (breathing phase from EEG)
python analysis/make_split_all70.py                 # checks that the committed split is reproduced
python analysis/train_exp1_all70.py                 # baselines, frozen model, LoRA (MPS on a Mac)
python analysis/eval_exp1_all70.py
python analysis/fig_exp1_all70.py

# 4. Experiments 2 and 3 (meditation versus thinking)
python analysis/exp23_audit.py
python analysis/exp23_extract.py                    # breathing features, band power, frozen-model embeddings
python analysis/exp23_models.py                     # stage 1 baselines
python analysis/exp23_fig.py
python analysis/train_exp2_lora.py                  # LoRA fine-tuning (stage 2)
python analysis/exp23_breath_spans.py               # longer breathing spans
python analysis/exp23_stage2.py
python analysis/exp23_stage2_fig.py
```

Notes:

- The scripts are the ones that produced the committed results, copied unchanged except for two small edits: `run_prep_clean_all74.py` now reads `splits/` from this folder, and `fig_exp1_all70.py` places the p-values under the axis labels (they previously overlapped the title) and accepts `--comparison-only` to redraw that figure from the JSON alone.
- `make_split_all70.py` and `merge_rois_all74.py` were written afterwards to document steps that were originally done inline; `make_split_all70.py` reproduces `splits/all70_stratified_split.json` exactly, and `merge_rois_all74.py` reproduces the content of the merged four-region file (checked against the original on the Mac).
- The Universal Brain Model weights are distributed by Meta under a non-commercial licence (CC BY-NC 4.0); the package code is MIT.

## Data and citation

The data are public under CC0 and are not stored here. Please cite:

> Delorme, A., & Braboszcz, C. (2021). Meditation vs thinking task. OpenNeuro, ds003969, v1.0.0. https://doi.org/10.18112/openneuro.ds003969.v1.0.0
>
> Braboszcz, C., Cahn, B. R., Levy, J., Fernandez, M., & Delorme, A. (2017). Increased gamma brainwave amplitude compared to control in three different meditation traditions. *PLOS ONE*, 12(1), e0170647. https://doi.org/10.1371/journal.pone.0170647

The model is described in Banville, H., d'Ascoli, S., et al. (2026), *Universal Brain Model: A unified architecture to scale with human brain activity*, Meta FAIR, https://github.com/facebookresearch/universal-brain.
