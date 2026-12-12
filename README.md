# physiological-foundation-models

Fine-tuning and multimodal fusion of open foundation models on physiological and neuroimaging time-series data. The runs so far were done on an Apple MacBook Pro (M3 Pro) with PyTorch's Metal Performance Shaders (MPS) backend.

## Study 1 — [`chronos-pupil-breathing/`](chronos-pupil-breathing/README.md) (complete)

Amazon Chronos-2 Low-Rank Adaptation (LoRA) fine-tuning on resting pupil size and respiration (Kluger, Gross & Keitel, 2024; 56 participants, 40/8/8 participant-disjoint split). The study includes phase-locking analysis, zero-shot and LoRA forecasts, and an honest linear ridge baseline comparison. On the held-out participants, LoRA improved on zero-shot Chronos-2, and the linear ridge model on the pupil's own recent past was still at least as accurate. Adding respiration did not improve forecasts for participants the model had not seen.

## Study 2 — Meta Universal Brain Model + respiration on OpenNeuro `ds003969` (in progress)

EEG–respiration integration across breath-phase decoding and meditation-versus-thinking classification. The study will sit in its own directory beside `chronos-pupil-breathing/` when it is ready to share.

## Data privacy and licensing

No third-party raw physiological data or model checkpoints are committed. Each study provides a download script to fetch the public source dataset directly. Code in this repository is released under the MIT License (see [`LICENSE`](LICENSE)). The source datasets remain under their authors' own terms.
