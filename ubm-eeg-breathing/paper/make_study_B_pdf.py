"""Build study_B_ubm_eeg_breathing.pdf.  Run from the repository root or from this folder:
    python ubm-eeg-breathing/paper/make_study_B_pdf.py
Needs reportlab and matplotlib. Every number below is copied from ../results/ (qc_all74.json,
topo_all64_*_all74.json, csd_three_way_comparison_all74.json, coupling_group_regression_all74.json,
summary_tables_all74.md, exp1_all70_results.json, exp23_stage1_baselines.json, exp23_stage2.json,
exp2_lora_train.json, exp23_audit.json).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from paper_tools.academic_pdf import P, Spacer, abstract_box, build, bullets, figure, table  # noqa: E402

FIG = os.path.join(HERE, "..", "figs")
OUT = os.path.join(HERE, "study_B_ubm_eeg_breathing.pdf")
REPO = "https://github.com/mmelnychuk/physiological-foundation-models"
f = lambda name: os.path.join(FIG, name)

TITLE = ("Breathing in the brain's rhythms, and what a brain foundation model can learn from it: "
         "respiratory coupling of scalp EEG and fine-tuning of the Universal Brain Model in meditators and controls")

story = [
    P(TITLE, "title"),
    P("Michael Melnychuk", "author"),
    P(f"Independent project, December 2026. Code, results and figures: {REPO} (folder ubm-eeg-breathing). Not peer reviewed.", "affil"),
    abstract_box([
        "Breathing shapes brain activity, but it is unclear how much of this a modern brain foundation model can use. I analysed a public "
        "EEG dataset recorded while meditators and non-meditators alternated between meditation and active thinking (OpenNeuro ds003969; "
        "70 usable participants: 54 meditators, 16 controls) with a breathing belt. After careful artefact cleaning, I first measured, at all "
        "64 electrodes, how much the power of each brain rhythm rises and falls across the breathing cycle. Fast rhythms (beta and gamma) "
        "were modulated most consistently across people over the top of the head, peaking early in exhalation; this central 'crown' survived "
        "a surface Laplacian, a reference-free spatial filter that suppresses activity spread from far away. Slower theta and alpha "
        "rhythms showed weaker, mainly posterior effects.",
        "I then fine-tuned Meta's Universal Brain Model, an openly released EEG foundation model, on a laptop with Low-Rank Adaptation (LoRA), "
        "and compared it with simple baselines on 11 participants it had never seen. Experiment 1 asked whether the breathing phase can be "
        "read from the EEG: all models did so only very weakly (mean phase error about 81°, close to the 90° of guessing); the frozen model "
        "with a simple linear read-out was the only one to beat a constant guess, and fine-tuning did not help. Experiments 2 and 3 asked "
        "whether EEG or breathing can tell meditation from thinking: no EEG model did so reliably, fine-tuning over-fitted, breathing alone "
        "over a whole block did best (block-level area under the curve 0.723) but not significantly better than short windows, and adding "
        "EEG to breathing added nothing.",
        "The breathing–EEG coupling is real and spatially structured, but in these data a general-purpose brain foundation model, fine-tuned "
        "or not, could not turn it into reliable predictions for new people. Personalised models and respiration-aware training are the "
        "most promising next steps.",
    ], keywords="EEG; respiration; meditation; brain foundation model; Universal Brain Model; LoRA; surface Laplacian; interoception"),
    Spacer(1, 6),

    P("1. Introduction", "h1"),
    P("Breathing is one of the body's strongest and most regular rhythms, and it is increasingly clear that the brain follows it. Nasal "
      "breathing entrains oscillations in human limbic and cortical areas and affects memory and emotion judgements (Zelano et al., 2016), "
      "and breathing has been proposed as a fundamental rhythm that organises brain activity more broadly (Heck et al., 2017). Breathing is "
      "also linked to arousal: pupil size, an indirect index of the brainstem arousal system, follows the breathing cycle (Kluger et al., "
      "2024). In earlier work I proposed that breathing, the locus coeruleus arousal system and attention are coupled, and showed that "
      "breathing, a pupil marker of this system and an EEG marker of attention are synchronised (Melnychuk et al., 2018, 2021). Meditation, "
      "which often trains attention to the breath, is a natural setting in which to study these links."),
    P("At the same time, large 'foundation models' pretrained on thousands of hours of brain recordings have appeared. The Universal "
      "Brain Model released by Meta's FAIR Brain and AI team (Banville et al., 2026) reads EEG and several other brain-recording types and "
      "can be adapted to new tasks. Such models are usually adapted by fine-tuning; Low-Rank Adaptation (LoRA; Hu et al., 2021) makes this "
      "cheap enough to run on a laptop. Whether these models capture body-related signals such as breathing is an open question."),
    P("This study had two parts. First, a classical analysis: across the scalp, how strongly and at what point in the breath is each EEG "
      "rhythm modulated by breathing? Second, three machine-learning experiments with held-out participants: (1) can the breathing phase be "
      "decoded from the EEG; (2) can the EEG tell meditation from active thinking; and (3) does breathing information help with that "
      "distinction, alone or combined with EEG? In each experiment the fine-tuned foundation model was compared with simple baselines."),

    P("2. Methods", "h1"),
    P("2.1 Dataset", "h2"),
    P("The data are the 'Meditation vs thinking task' dataset shared by Delorme and Braboszcz on OpenNeuro (ds003969; Delorme &amp; "
      "Braboszcz, 2021), recorded at the Meditation Research Institute in Rishikesh, India, and described in Braboszcz et al. (2017). "
      "Participants sat with eyes closed and performed four blocks: two meditation blocks interleaved with two blocks in which they were asked "
      "to think actively; half started with meditation. The first meditation block was breath counting for everyone; the second was "
      "meditation in the participant's own tradition (breath counting again for controls). EEG was recorded from 64 BioSemi electrodes, "
      "and breathing with a respiration belt. Of the 98 participants in the dataset, 74 had a breathing channel. Seventy of these had at "
      "least 150 seconds of data in which both the EEG and the breathing were clean, and these 70 were analysed: 54 meditators (20 Isha, 18 "
      "Vipassana, 14 Himalayan tradition and 2 with an undocumented group code 'tm') and 16 controls. The data are public (CC0) and are "
      "downloaded by the scripts; they are not stored in the repository."),
    P("2.2 Cleaning the EEG and the breathing signal", "h2"),
    P("EEG cleaning followed the procedure of my earlier study (Melnychuk et al., 2021), implemented in MNE-Python (Gramfort et al., 2013): "
      "removal of mains interference, independent component analysis (extended Infomax) on 1–100 Hz data, automatic labelling of the "
      "components with ICLabel (Pion-Tonachini et al., 2019) and removal of components classified as eye, muscle, heart, line or channel "
      "noise with probability of at least 0.7, then 1–40 Hz filtering, interpolation of bad channels and re-referencing to the average of "
      "all electrodes. Across 294 blocks, 2,784 components were removed (1,229 channel noise, 1,076 muscle, 465 eye blink, 14 heart). "
      "The breathing belt was resampled to 16 Hz, lightly smoothed, z-scored within each block, and its phase was obtained with the Hilbert "
      "transform. Phase runs from −180° to 0° during inhalation and from 0° to +180° during exhalation. Eight-second windows were kept only "
      "if both the EEG and the breathing passed quality checks (for breathing: a clear, regular cycle). Only 34.15% of all windows passed "
      "both checks, which is why four participants fell below the 150-second minimum."),
    P("2.3 Breathing–EEG coupling at every electrode", "h2"),
    P("For each electrode, the power of five rhythms (delta 1–3 Hz, theta 3–7 Hz, alpha 8–13 Hz, beta 13–30 Hz, gamma 30–40 Hz) and two "
      "ratios (theta/beta and alpha/delta) was computed in 1-second windows every 0.1 seconds. For each person and electrode, a smooth "
      "sinusoid was fitted to power as a function of breathing phase; its height (amplitude) measures how strongly power rises and falls "
      "across the breath, and its peak shows where in the breath power is highest. Two summaries were tested: the <i>group</i> effect, "
      "which is large only if people peak at similar points in the breath, and the <i>within-participant</i> effect, which asks whether "
      "each person shows modulation at all, whatever its timing. Chance levels came from 2,000 versions in which the breathing was "
      "circularly shifted in time, and the false-discovery rate across the 64 electrodes was controlled with the Benjamini–Hochberg "
      "procedure (Benjamini &amp; Hochberg, 1995)."),
    P("Because the average reference can spread activity across the scalp, the analysis was repeated after a surface Laplacian "
      "(current source density; Perrin et al., 1989; Kayser &amp; Tenke, 2015). The Laplacian acts as a spatial sharpening filter: it "
      "suppresses broad activity carried from distant sources and is independent of the reference, so a hotspot that survives it is more "
      "likely to be generated locally. It was applied to the cleaned EEG in true physical units (microvolts), before any scaling."),
    P("2.4 The foundation model and the comparison models", "h2"),
    P("The Universal Brain Model (package universal-brain 0.1.1, 'small' encoder) takes 8-second EEG windows at 200 Hz and represents each "
      "half-second as a 384-number summary. It was used in two ways: <i>frozen</i>, with a simple linear model (ridge or logistic regression) "
      "trained on its summaries, and <i>fine-tuned</i> with LoRA (rank 8, 294,912 trainable parameters) plus a small output layer, trained "
      "on an Apple MacBook Pro (M3 Pro, 18 GB) using its graphics processor. The comparison models were a constant guess, linear models on "
      "the raw EEG, and linear models on the power of each rhythm at each electrode ('band power'), which is the classical approach."),
    P("2.5 Experiments and evaluation", "h2"),
    P("All three experiments used the same split of the 70 participants, balanced for group: 48 for training, 11 for choosing settings "
      "(validation) and 11 for the final test (8 meditators, 3 controls). No participant appears in more than one set. "
      "<b>Experiment 1</b> predicted the breathing phase every half-second from the EEG; accuracy was measured as the cosine similarity "
      "between the predicted and true phase (1 = perfect, 0 = no relationship), averaged within each test participant, and compared with "
      "1,000 circularly shifted versions. <b>Experiment 2</b> classified each 8-second window as meditation or thinking from the EEG. "
      "<b>Experiment 3</b> did the same from breathing features (breathing rate, regularity, depth and timing), over 8-second windows and "
      "over longer spans up to a whole block, and combined breathing with EEG. Classification was summarised with the area under the "
      "receiver-operating-characteristic curve (AUC; 0.5 = chance, 1 = perfect) at the level of windows, blocks and participants. Paired "
      "comparisons over participants used t-tests and Wilcoxon tests. All p-values are uncorrected unless stated."),

    P("3. Results", "h1"),
    P("3.1 Fast rhythms are modulated by breathing over the top of the head", "h2"),
    P("With the average reference, the group effect passed the false-discovery threshold at 63 of 64 electrodes for beta and 53 for gamma, "
      "but at fewer electrodes for theta (25), alpha (23), theta/beta (36), alpha/delta (19) and none for delta. Within individuals, "
      "modulation was significant almost everywhere (for example 64 of 64 electrodes for alpha, beta and gamma), meaning that nearly "
      "everyone's EEG power varies with the breath, but with different timing in different people."),
    figure(f("topo_all64_group_sinusoid_all74.png"),
           "<b>Figure 1.</b> Group (phase-consistent) breathing modulation of EEG power at 64 electrodes with the average reference "
           "(n = 70). Colour = group sinusoid amplitude (higher = stronger modulation that is consistent across people). Filled stars: "
           "significant after false-discovery-rate correction; open circles: uncorrected p &lt; 0.05 only. The 'max at' label under each "
           "map names the first of many electrodes tied at the smallest possible p-value and should not be read as the true maximum.", max_h_mm=80),
    P("After the surface Laplacian (Figure 2), the beta and gamma effects remained strong (52 and 42 significant electrodes) and became "
      "more focused on a central 'crown' around Cz: the ratio of the central-crown amplitude to the scalp-edge amplitude rose from 1.74 to "
      "2.40 for beta and from 1.91 to 2.05 for gamma. The strongest electrodes were Cz, C2, FC2, FCz and CP4 for beta, and Cz, C1, CP2, C2 "
      "and FC1 for gamma. The timing was unchanged: crown power peaked at +61° (beta) and +66° (gamma), early in exhalation. The slower "
      "rhythms were weaker and more posterior: theta (10 significant electrodes) was strongest at POz, PO3, PO4 and Oz and peaked late in "
      "exhalation (about +120° to +140°), and alpha (11 electrodes) was strongest at POz, CPz and CP1 (about +70° to +110°)."),
    P("One result needs a caution. Under the Laplacian, a single isolated alpha hotspot appears at F7 (significant, peak at −2°) that was not "
      "significant with the average reference. F7 lies at the lateral front edge of the electrode cap, close to the eye and the temporal "
      "jaw muscle, and the Laplacian is least well constrained at the edge of the montage. I therefore treat this spot as a probable edge "
      "or muscle artefact rather than a brain effect."),
    figure(f("topo_all64_uv_csd_group_sinusoid_all74.png"),
           "<b>Figure 2.</b> Group breathing modulation after the surface Laplacian (current source density, true physical units; n = 70). "
           "Same layout as Figure 1. The beta and gamma effects concentrate on a central crown around Cz. The isolated alpha spot at the "
           "left frontal edge (F7) is probably an edge or muscle artefact (see text)."),
    figure(f("topo_all64_uv_csd_within_sinusoid_all74.png"),
           "<b>Figure 3.</b> Within-participant breathing modulation after the surface Laplacian: mean of each person's modulation relative "
           "to their own chance level (higher = stronger than chance, regardless of timing). Modulation is significant at nearly all "
           "electrodes for alpha, beta and gamma, which is compatible with a widespread physiological contribution as well as a neural one."),
    P("Three further checks are worth reporting. First, a frontal (Fz) theta/beta modulation reported in my earlier study (Melnychuk et al., "
      "2021) was not seen in this different dataset (repeated-measures analysis of variance across breathing-phase bins, F = 0.82, "
      "p = 0.56). Second, meditators and controls did not differ reliably in coupling strength; comparing 7 rhythms and ratios at 4 "
      "regions, only Fz gamma reached p = 0.049, uncorrected. Third, years of meditation practice correlated "
      "weakly with Fz gamma coupling (r = 0.32, p = 0.009, n = 68), but this was one of about 1,000 exploratory tests, of which 21 were "
      "below 0.05 (about 50 would be expected by chance if the tests were independent), so it is not a finding."),

    P("3.2 Experiment 1: breathing phase can barely be read from the EEG", "h2"),
    P("All models, including a constant guess that ignores the EEG, reached a mean cosine of about 0.11–0.13 on the 11 test participants, "
      "and the mean phase error was about 81°, close to the 90° expected from guessing (Figure 4). The constant guess scores above zero only "
      "because people spend more time in some parts of the breath than others. The frozen foundation model with a linear read-out was the "
      "only model to beat the constant guess (by 0.0082 per participant; better in 9 of 11; p = 0.0075) and was above its circular-shift "
      "chance level (p = 0.001). The best classical model, band power over five neighbouring half-seconds, was just above its chance level "
      "(p = 0.039) but no better than the constant guess."),
    P("Fine-tuning did not help. The LoRA model reached 0.1040 per participant, against 0.1071 for the best classical model (difference "
      "−0.0031; p = 0.80) and 0.1077 for the constant guess. Its validation score never rose above the constant guess during training. It "
      "appears above its own chance level only because its predictions were more variable and biased, which lowers its shifted-breathing "
      "baseline. Figure 5 shows why the numbers are so low: the predicted phase stays almost flat while the true phase swings through "
      "every breath."),
    figure(f("exp1_all70_model_comparison.png"),
           "<b>Figure 4.</b> Experiment 1: decoding breathing phase from 64-channel EEG in 11 held-out participants. Bars: mean ± standard "
           "error of the per-participant mean cosine similarity (higher = better). Dots: individual participants (green = controls). Grey "
           "bands: 95% range of each model's circular-shift chance distribution. The p-value under each label is the one-sided "
           "circular-shift p for the participant mean. K = constant guess; A1–A3c = classical linear models; B = frozen foundation model "
           "plus ridge regression; C = LoRA fine-tuned foundation model."),
    figure(f("exp1_all70_pred_vs_real.png"),
           "<b>Figure 5.</b> Predicted versus real breathing phase for two test participants (the best and the median participant for the "
           "fine-tuned model). Top: breathing belt. Middle and bottom: the sine and cosine of the true phase (black) and the predictions of "
           "the fine-tuned model (red) and the best classical model (blue). The predictions stay close to a flat line.", max_h_mm=110),

    P("3.3 Experiment 2: the EEG does not reliably tell meditation from thinking", "h2"),
    P("On held-out participants, EEG band power reached a participant-level AUC of 0.605 ± 0.049 and the frozen foundation model 0.587 ± "
      "0.075 (mean ± standard error over 10 test participants with enough data). Neither differed significantly from chance or from each "
      "other (Figure 6). Individual participants ranged from well below to well above chance, with the sign flipping between people."),
    P("Fine-tuning over-fitted. Training-set AUC rose to 0.93 while validation AUC stayed between 0.53 and 0.56 (best 0.558 at epoch 2). "
      "On the test participants the fine-tuned model scored 0.432 at window level (below chance), 0.498 at block level and 0.558 ± 0.063 at "
      "participant level, and it was not better than the frozen model, band power or the breathing model in any paired comparison."),
    figure(f("exp23_baselines_comparison.png"),
           "<b>Figure 6.</b> Stage 1 of Experiments 2 and 3: classifying meditation versus thinking in 8-second windows. Bars: mean ± standard "
           "error of within-participant AUC over 10 test participants (higher = better; 0.5 = chance, dashed line). Red diamonds: AUC "
           "over all 43 test blocks. Blue: EEG only; orange: breathing only; green: breathing and EEG combined."),

    P("3.4 Experiment 3: breathing differs between meditation and thinking, but EEG adds nothing", "h2"),
    P("In the 47 training participants with both conditions, breathing during meditation was slower, deeper and more spectrally regular "
      "than during active thinking (Figure 7). Over whole blocks, the interval between breaths was longer (standardised difference +0.51, "
      "p = 0.001), the breathing rate lower (−0.50, p = 0.001) and breaths larger (+0.43, p = 0.007). This agrees with the observation that "
      "meditators often breathe more slowly and regularly when absorbed."),
    P("One result is an open question. Two measures of breathing variability disagree: the standard deviation of the intervals between "
      "breaths was <i>higher</i> during meditation (+0.45, p = 0.010), whereas the spread (interquartile range) of the instantaneous "
      "breathing frequency was <i>lower</i> (−0.31, p = 0.011). Possible explanations include occasional very long pauses, slow drifts "
      "within a block, or the way individual breaths are detected from the phase. This has not yet been resolved."),
    figure(f("exp23_breathing_features.png"),
           "<b>Figure 7.</b> Left: how each 8-second breathing feature differs between meditation and thinking within participants "
           "(standardised units; positive = higher during meditation; mean ± standard error; blue = 47 training participants, red = 10 test "
           "participants). Right: predicted probability of meditation over time for two test participants (grey background = true "
           "meditation)."),
    P("Using breathing alone, the 8-second classifier reached a window-level AUC of 0.634 and a participant-level AUC of 0.615 ± 0.073, not "
      "significantly above chance. Longer spans helped somewhat (Figure 8): the block-level AUC was 0.723 when each whole block was "
      "summarised, against 0.641 for 8-second windows. On the 35 test blocks that every span could score, the AUCs were 0.612 (8 s), 0.687 "
      "(32 s), 0.680 (64 s) and 0.677 (whole block). None of the improvements over 8-second windows was significant (whole block versus "
      "8 s: +0.125 within-participant block AUC, p = 0.30), partly because with two blocks per condition the within-participant score can "
      "take only five values."),
    P("Adding EEG to breathing did not help. When the weight given to EEG was chosen on the validation participants, it was 0.00 for band "
      "power, the frozen model and the fine-tuned model alike, so the combined model was simply the breathing model. Combining the "
      "features directly gave lower block-level AUCs (0.628 with band power, 0.610 with the frozen model) than breathing alone (0.723)."),
    figure(f("exp23_longer_breath_windows.png"),
           "<b>Figure 8.</b> Experiment 3 with longer breathing spans. (A) AUC against span length (higher = better; 0.5 = chance) for "
           "spans, test blocks, validation blocks and within participants. (B) Whole-block breathing features, meditation minus thinking. "
           "(C) The whole-block breathing model's score for each held-out block (above zero = predicted meditation)."),
    figure(f("exp23_stage2_comparison.png"),
           "<b>Figure 9.</b> Summary of Experiments 2 and 3. (A) Window-level models, including the fine-tuned model (E3, red). (B) "
           "Block-level models: whole-block breathing, EEG models and their combinations. Bars: within-participant AUC, mean ± standard "
           "error over 10 test participants; red diamonds: AUC over all test blocks; dashed line: chance."),

    P("4. Discussion", "h1"),
    P("The classical analysis shows that breathing is reflected in scalp EEG in a structured way. The most consistent effect across people "
      "was in fast rhythms over the top of the head, peaking early in exhalation, and it survived a reference-free spatial filter that "
      "removes activity spread from far away. This makes a pure reference or volume-conduction explanation unlikely. It does not rule out "
      "locally generated muscle activity, which is also spatially focal, nor small breathing-related movements. Within individuals, "
      "modulation was present almost everywhere, which suggests that breathing influences the EEG broadly, with person-specific timing."),
    P("The machine-learning experiments were largely negative, and they are reported as such. A large pretrained brain model, frozen or "
      "fine-tuned, could not reliably recover the breathing phase from the EEG of new people, nor tell meditation from active thinking. "
      "The frozen model did capture a small amount of breathing-related information that a constant guess lacks, but fine-tuning on 48 "
      "participants did not add to it and over-fitted in the classification task. Breathing itself was the most informative signal for "
      "telling meditation from thinking, especially over whole blocks, and EEG added nothing on top of it."),
    P("Two features of the data probably explain much of this. First, the breathing–EEG relationship differs between people, both in "
      "strength and timing, so a model trained on one group of people transfers poorly to another. Second, the model's input was scaled "
      "separately for each channel and block, which removes absolute power differences that a classical analysis can use. The study also "
      "had a modest test set of 11 people. In short, the coupling is real, but extracting it for new individuals needs approaches that "
      "respect individual differences."),

    P("5. Limitations", "h1"),
    *bullets([
        "One participant split, 11 test participants (10 for Experiments 2 and 3), one fine-tuning configuration and one random seed. "
        "Most p-values are uncorrected.",
        "Only 34% of windows had both clean EEG and clean breathing. Requiring clean breathing selected more meditation than thinking "
        "windows (61.7% meditation in the test set), so the classifiers were trained and tested on a selected subset.",
        "Each condition was recorded as a separate block, so meditation versus thinking is confounded with time within the session.",
        "The breathing belt was z-scored within each block, which removes absolute breathing depth; the EEG fed to the foundation model "
        "was scaled per channel and block, which removes absolute power.",
        "Muscle activity cannot be fully excluded as a source of the central fast-rhythm effect; the Laplacian rules out only distant "
        "sources. Fp1 was interpolated in every block.",
        "The breathing phase was computed over whole blocks (not causally), which is appropriate for analysis but not for real-time use.",
        "The Universal Brain Model was pretrained on many public EEG datasets, including from OpenNeuro. I could not confirm whether "
        "ds003969 was among them, so some overlap with the pretraining data cannot be excluded.",
        "Independent component analysis reached its iteration limit in 206 of 294 blocks, so full convergence is not claimed.",
        "The interval-variability versus frequency-variability discrepancy in the breathing features is unresolved.",
    ]),

    P("6. Future research directions", "h1"),
    *bullets([
        "<b>Personalised fine-tuning.</b> Adapt the model to each person with a short calibration recording and test it on later data "
        "from the same person; the coupling maps suggest that individual timing matters.",
        "<b>Longer context windows.</b> The model sees 8 seconds, about two breaths. Longer contexts, or pooling over whole blocks as "
        "the breathing model does, may capture slow breathing-related changes better.",
        "<b>Subject-adaptive normalisation.</b> Re-express each person's EEG and breathing relative to their own baseline and "
        "breathing–EEG timing before training a shared model.",
        "<b>Respiration-aware pretraining.</b> Include breathing as an input or prediction target during pretraining, so that the model "
        "learns body–brain coupling rather than treating breathing-related activity as noise.",
        "<b>The coupling map as a prior.</b> Use the electrode-by-rhythm coupling maps found here to guide which channels and rhythms a "
        "model attends to, or to initialise its read-out.",
        "<b>Multiple splits and seeds.</b> Repeat every experiment over several participant splits and random seeds and report the spread, "
        "with correction for multiple comparisons.",
        "<b>Larger datasets.</b> Pool other public EEG recordings with a breathing channel so that a model can be trained on many hundreds "
        "of people.",
        "<b>Pupil, EEG and breathing together.</b> Record all three at once to test directly whether breathing-linked arousal changes "
        "(pupil) explain the breathing-linked EEG changes.",
        "<b>Resolve the variability discrepancy.</b> Examine individual breaths, pauses and within-block drift to understand why the two "
        "variability measures disagree.",
    ]),

    P("7. Data and code availability", "h1"),
    P(f"Code, summary results, the participant split and figures are at {REPO} in the folder ubm-eeg-breathing, released under the MIT "
      "licence. The EEG data are public on OpenNeuro (ds003969, CC0) and are downloaded by the scripts; no raw or derived signal data, model "
      "weights or fine-tuned checkpoints are included. The Universal Brain Model weights are distributed by Meta under a non-commercial "
      "licence.", "left"),
    P("Acknowledgement and contributions", "h2"),
    P("Study design, choice of dataset, the EEG cleaning procedure (taken from my 2021 study), the decision to model breathing modulation "
      "with an unbinned sinusoid tested against circular shifts rather than a repeated-measures analysis of variance across phase bins, the "
      "decision to run the analysis on all participants and all 64 electrodes, the request for the surface Laplacian in true physical units, "
      "the choice of experiments and the interpretation are by Michael Melnychuk. An AI coding assistant helped write and run the code and "
      "draft this report under his direction; all numbers were checked against the saved result files."),

    P("References", "h1"),
    P("Banville, H., d'Ascoli, S., Dahan, S., Gadonneix, J., Aristimunha, B., et al. (2026). Universal Brain Model: A unified architecture "
      "to scale with human brain activity. Meta FAIR. https://github.com/facebookresearch/universal-brain; "
      "https://aidemos.atmeta.com/universal-brain/", "ref"),
    P("Benjamini, Y., &amp; Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple "
      "testing. <i>Journal of the Royal Statistical Society: Series B</i>, 57(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x",
      "ref"),
    P("Braboszcz, C., Cahn, B. R., Levy, J., Fernandez, M., &amp; Delorme, A. (2017). Increased gamma brainwave amplitude compared to "
      "control in three different meditation traditions. <i>PLOS ONE</i>, 12(1), e0170647. https://doi.org/10.1371/journal.pone.0170647",
      "ref"),
    P("Delorme, A., &amp; Braboszcz, C. (2021). Meditation vs thinking task [Data set]. OpenNeuro, ds003969, version 1.0.0. "
      "https://doi.org/10.18112/openneuro.ds003969.v1.0.0", "ref"),
    P("Gramfort, A., Luessi, M., Larson, E., Engemann, D. A., Strohmeier, D., Brodbeck, C., Goj, R., Jas, M., Brooks, T., Parkkonen, L., "
      "&amp; Hämäläinen, M. (2013). MEG and EEG data analysis with MNE-Python. <i>Frontiers in Neuroscience</i>, 7, 267. "
      "https://doi.org/10.3389/fnins.2013.00267", "ref"),
    P("Heck, D. H., McAfee, S. S., Liu, Y., Babajani-Feremi, A., Rezaie, R., Freeman, W. J., et al. (2017). Breathing as a fundamental "
      "rhythm of brain function. <i>Frontiers in Neural Circuits</i>, 10, 115. https://doi.org/10.3389/fncir.2016.00115", "ref"),
    P("Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., &amp; Chen, W. (2021). LoRA: Low-rank adaptation of large "
      "language models. arXiv:2106.09685. https://arxiv.org/abs/2106.09685", "ref"),
    P("Kayser, J., &amp; Tenke, C. E. (2015). On the benefits of using surface Laplacian (current source density) methodology in "
      "electrophysiology. <i>International Journal of Psychophysiology</i>, 97(3), 171–173. https://doi.org/10.1016/j.ijpsycho.2015.06.001",
      "ref"),
    P("Kluger, D. S., Gross, J., &amp; Keitel, C. (2024). A dynamic link between respiration and arousal. <i>Journal of Neuroscience</i>, "
      "44(47), e1173242024. https://doi.org/10.1523/JNEUROSCI.1173-24.2024", "ref"),
    P("Melnychuk, M. C., Dockree, P. M., O'Connell, R. G., Murphy, P. R., Balsters, J. H., &amp; Robertson, I. H. (2018). Coupling of "
      "respiration and attention via the locus coeruleus: Effects of meditation and pranayama. <i>Psychophysiology</i>, 55(9), e13091. "
      "https://doi.org/10.1111/psyp.13091", "ref"),
    P("Melnychuk, M. C., Robertson, I. H., Plini, E. R. G., &amp; Dockree, P. M. (2021). A bridge between the breath and the brain: "
      "Synchronization of respiration, a pupillometric marker of the locus coeruleus, and an EEG marker of attentional control state. "
      "<i>Brain Sciences</i>, 11(10), 1324. https://doi.org/10.3390/brainsci11101324", "ref"),
    P("Perrin, F., Pernier, J., Bertrand, O., &amp; Echallier, J. F. (1989). Spherical splines for scalp potential and current density "
      "mapping. <i>Electroencephalography and Clinical Neurophysiology</i>, 72(2), 184–187. https://doi.org/10.1016/0013-4694(89)90180-6",
      "ref"),
    P("Pion-Tonachini, L., Kreutz-Delgado, K., &amp; Makeig, S. (2019). ICLabel: An automated electroencephalographic independent "
      "component classifier, dataset, and website. <i>NeuroImage</i>, 198, 181–197. https://doi.org/10.1016/j.neuroimage.2019.05.026", "ref"),
    P("Zelano, C., Jiang, H., Zhou, G., Arora, N., Schuele, S., Rosenow, J., &amp; Gottfried, J. A. (2016). Nasal respiration entrains human "
      "limbic oscillations and modulates cognitive function. <i>Journal of Neuroscience</i>, 36(49), 12448–12467. "
      "https://doi.org/10.1523/JNEUROSCI.2586-16.2016", "ref"),
]

if __name__ == "__main__":
    build(OUT, story, "Melnychuk (2026). Breathing, EEG rhythms and fine-tuning the Universal Brain Model", TITLE)
    print("wrote", OUT)
