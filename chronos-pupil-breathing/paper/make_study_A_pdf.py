"""Build study_A_chronos_pupil_breathing.pdf.  Run from the repository root or from this folder:
    python chronos-pupil-breathing/paper/make_study_A_pdf.py
Needs reportlab and matplotlib. Every number below is copied from ../results/ (metrics_mac1000.json,
metrics.json, linear_ridge.json, kluger_plv.json, report_mac1000.txt) and ../README.md.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from paper_tools.academic_pdf import P, PageBreak, Spacer, abstract_box, build, bullets, figure, table  # noqa: E402

FIG = os.path.join(HERE, "..", "figs")
OUT = os.path.join(HERE, "study_A_chronos_pupil_breathing.pdf")
REPO = "https://github.com/mmelnychuk/physiological-foundation-models"

TITLE = "Does breathing help a time-series foundation model forecast pupil size? Fine-tuning Chronos-2 on resting physiological recordings"

story = [
    P(TITLE, "title"),
    P("Michael Melnychuk", "author"),
    P(f"Independent project, December 2026. Code, results and figures: {REPO} (folder chronos-pupil-breathing). "
      "Not peer reviewed.", "affil"),
    abstract_box([
        "Pupil size rises and falls slightly with each breath, and both are thought to reflect the brain's arousal system. "
        "This study asked three practical questions. Can a pretrained time-series foundation model, Amazon's Chronos-2, forecast the next "
        "3 seconds of resting pupil size from the previous 32 seconds? Does a small, low-cost fine-tuning step (Low-Rank Adaptation, LoRA) "
        "make it better? And does giving the model the breathing signal as extra input improve forecasts for people it has never seen?",
        "I used a public dataset of 56 people resting quietly for five minutes while breathing and pupil size were recorded "
        "(Kluger, Gross and Keitel, 2024). Breathing and pupil size were clearly linked: 33 of 56 people showed phase locking above their own "
        "chance threshold, and the group phase-locking value was 0.399 against 0.177 when the breathing was shifted in time (p = 0.0002). "
        "For forecasting, the participants were split into 40 for training, 8 for choosing settings and 8 held out for the final test. "
        "Without any training, Chronos-2 reduced the forecast error by 36.7% compared with simply repeating the last value. "
        "LoRA fine-tuning for 1,000 steps on a laptop raised this to 48.0% and was better than the untrained model in all 8 test participants. "
        "However, a plain linear regression on the pupil's own recent past did at least as well (50.8%), and adding breathing did not improve "
        "the forecasts of either model for the unseen people (LoRA: error change −0.0009, p = 0.91).",
        "In short, fine-tuning a foundation model on physiological data worked technically and helped the model, but it did not beat a simple "
        "baseline, and the breathing–pupil link, although real, was not usable by a single model trained across many people. "
        "The most promising next step is to model each person's own breathing–pupil timing.",
    ], keywords="pupillometry; respiration; arousal; time-series foundation model; Chronos-2; LoRA fine-tuning; forecasting"),
    Spacer(1, 6),

    P("1. Introduction", "h1"),
    P("Breathing is not only about gas exchange. A growing body of work shows that the rhythm of breathing is reflected in brain activity "
      "and in behaviour (Heck et al., 2017; Zelano et al., 2016). One proposed route runs through the locus coeruleus, a small brainstem "
      "nucleus that sets the brain's general level of arousal and whose activity is indirectly reflected in pupil size. Earlier work by the "
      "author linked breathing, the pupil and attention through this system (Melnychuk et al., 2018, 2021), and Kluger, Gross and Keitel "
      "(2024) recently showed a robust coupling between breathing and pupil size in 56 resting participants, which was weaker during a "
      "task and followed changes in breathing rate."),
    P("If breathing and pupil size are coupled, then knowing what the breathing is doing should, in principle, help to predict what the pupil "
      "will do next. This is a natural test for the new generation of time-series foundation models: large neural networks pretrained on "
      "many kinds of time series that can forecast a new signal without being trained on it. Chronos (Ansari et al., 2024) and its successor "
      "Chronos-2 (Ansari et al., 2025) are openly released examples. Chronos-2 can also take additional signals, called covariates, as "
      "input, which makes it possible to give it the breathing signal alongside the pupil."),
    P("Foundation models are usually adapted to a new domain by fine-tuning. Low-Rank Adaptation (LoRA; Hu et al., 2021) trains only a small "
      "number of extra parameters, which makes fine-tuning possible on an ordinary laptop. This study therefore asked: (1) how well does "
      "Chronos-2 forecast resting pupil size without training; (2) does LoRA fine-tuning improve it; and (3) does adding breathing help for "
      "people the model has not seen? Because a sophisticated model is only useful if it beats simple alternatives, every result is compared "
      "with simple baselines."),

    P("2. Methods", "h1"),
    P("2.1 Data", "h2"),
    P("The data are the resting-state recordings shared by Kluger, Gross and Keitel (2024) on the Open Science Framework "
      "(https://osf.io/ysb3g). Fifty-six adults fixated a point for five minutes in a magnetoencephalography laboratory, so the lighting was "
      "constant. Breathing was recorded with a chest belt and pupil area with an eye tracker, both at 600 samples per second and "
      "preprocessed by the original authors, including interpolation over blinks. The data are not redistributed in the repository; a "
      "download script fetches them from the original source."),
    P("2.2 Preparing the signals", "h2"),
    P("Both signals were band-pass filtered between 0.1 and 1 Hz with a causal filter (one that uses only past samples, so that no future "
      "information leaks into a forecast), averaged down to 16 samples per second, and the first 20 seconds were dropped to remove the filter's "
      "start-up effect. This left 280 seconds (4,480 samples) per person. Each signal was converted to z-scores per person. A check showed "
      "that this choice did not change the zero-shot Chronos-2 results (0.00 percentage points) and changed the linear baseline by 1.9 points "
      "on average."),
    P("2.3 Who was used for what", "h2"),
    P("People, not time windows, were split: 40 for training, 8 for choosing settings (validation) and 8 for the final test, using a fixed "
      "random seed. Nobody appears in more than one group, so the test measures how well a model works for a new person. The test set was "
      "scored only after all choices had been fixed."),
    P("2.4 Forecasting task and models", "h2"),
    P("Each model saw 32 seconds of pupil (512 samples) and had to forecast the next 3 seconds (48 samples), roughly one breath. Forecast "
      "windows started every 2 seconds, giving 123 windows per person. The following models were compared:"),
    *bullets([
        "<b>Persistence</b>: repeat the last observed value. <b>Predict zero</b>: predict the person's average (zero after filtering).",
        "<b>Zero-shot Chronos-2</b>: the pretrained model with no training, given the pupil alone, the pupil plus breathing, or the pupil plus "
        "breathing shifted by a third of the recording. The shifted version keeps the statistics of breathing but destroys its timing "
        "relative to the pupil, so it is a control for whether the timing matters.",
        "<b>LoRA fine-tuned Chronos-2</b>: rank 8, learning rate 0.0001, 16 windows per step, one random seed, with early stopping on the "
        "validation group. Two budgets were run: 400 steps on a Linux processor and 1,000 steps on an Apple MacBook Pro (M3 Pro, 18 GB) "
        "using its graphics processor.",
        "<b>Linear ridge regression</b>: a straight-line model that weights the last 512 samples of pupil and/or breathing, with the amount "
        "of regularisation chosen on the validation group.",
    ]),
    P("2.5 How performance was measured", "h2"),
    P("The main measure is the mean absolute error of the forecast in z-score units (lower is better). For readability it is also given as the "
      "improvement over persistence, in percent (higher is better). Because neighbouring windows overlap heavily, statistics treat each "
      "person as one observation: paired comparisons use an exact sign-flip permutation test over the 8 test participants. With 8 people "
      "the smallest possible two-sided p-value is 0.008."),
    P("2.6 Breathing–pupil coupling", "h2"),
    P("To check that the two signals are actually linked in these data, I computed the phase-locking value (Lachaux et al., 1999) at each "
      "person's own breathing frequency. The value runs from 0 (no consistent timing) to 1 (perfect timing). Each person's value was compared "
      "with 500 versions in which the breathing was shifted in time, and the group average was compared with 5,000 such shifted versions. "
      "The average timing offset between the two signals was summarised with circular statistics."),

    P("3. Results", "h1"),
    P("3.1 Breathing and pupil size are linked", "h2"),
    P("Thirty-three of the 56 people showed phase locking above their own 95th-percentile chance threshold (about 2.8 would be expected by "
      "chance). The group mean phase-locking value was 0.399, compared with 0.177 for shifted breathing (95th percentile of the shifted values "
      "0.196; p = 0.0002). On average the pupil cycle was offset from the breathing cycle by +97° (95% confidence interval +57° to +124°), "
      "roughly a quarter of a breath, but individual offsets were widely scattered (resultant length R = 0.32; Rayleigh p = 0.0029). An earlier "
      "coherence analysis agreed (29 of 56 people above threshold; correlation with the phase-locking value r = 0.84)."),
    figure(os.path.join(FIG, "kluger_phase_locking.png"),
           "<b>Figure 1.</b> Breathing–pupil phase locking in 56 resting participants. (a) Phase-locking value per person (higher = stronger "
           "locking); red bars exceed the person's own chance threshold (black tick). (b) Each person's average pupil-minus-breathing phase "
           "offset (angle) and locking strength (distance from centre); the black arrow is the group mean (+97°). (c) Observed group mean "
           "(red line) against 5,000 group means with time-shifted breathing (blue histogram)."),
    P("3.2 Fine-tuning helps Chronos-2, but a linear model is just as good", "h2"),
    P("Table 1 lists the test results. Untrained Chronos-2 already reduced the error by 36.7% compared with persistence, well beyond simply "
      "predicting the average (22.7%). LoRA fine-tuning improved it further: after 1,000 steps the error fell from 0.6181 to 0.5074 (48.0% "
      "improvement), and the fine-tuned model was better than the untrained one in 8 of 8 test participants (p = 0.008). Training for 1,000 "
      "rather than 400 steps also helped (0.5222 to 0.5074; 8 of 8, p = 0.008)."),
    P("The linear ridge model, however, did at least as well. Using only the pupil's recent past it reached an error of 0.4804 (50.8%), "
      "lower than the fine-tuned model in 7 of 8 test participants (mean difference 0.0270; p = 0.078). With breathing included in both, "
      "ridge was again lower, by 0.0221 (7 of 8; p = 0.164). These differences are not statistically significant with 8 people, so the fair "
      "summary is that fine-tuned Chronos-2 was roughly as good as, and certainly not better than, a simple linear model."),
    table([
        ["Model", "Test error (MAE, z units; lower is better)", "Improvement over persistence (higher is better)"],
        ["Persistence (repeat last value)", "0.9763", "0%"],
        ["Predict zero (person's average)", "0.7542", "+22.7%"],
        ["Zero-shot Chronos-2, pupil only", "0.6181", "+36.7%"],
        ["Zero-shot Chronos-2, + breathing", "0.6226", "+36.2%"],
        ["Zero-shot Chronos-2, + shifted breathing", "0.6190", "+36.6%"],
        ["LoRA 400 steps, pupil only / + breathing / + shifted", "0.5222 / 0.5226 / 0.5220", "+46.5% / +46.5% / +46.5%"],
        ["LoRA 1,000 steps, pupil only", "0.5074", "+48.0%"],
        ["LoRA 1,000 steps, + breathing", "0.5065", "+48.1%"],
        ["LoRA 1,000 steps, + shifted breathing", "0.5087", "+47.9%"],
        ["Linear ridge, pupil only", "0.4804", "+50.8%"],
        ["Linear ridge, breathing only", "0.7542", "+22.7%"],
        ["Linear ridge, pupil + breathing", "0.4844", "+50.4%"],
        ["Linear ridge, pupil + shifted breathing", "0.4838", "+50.4%"],
    ], [74, 50, 46], caption="<b>Table 1.</b> Three-second pupil forecasts for the 8 held-out test participants (984 windows). "
       "Values from results/metrics_mac1000.json, results/metrics.json and results/linear_ridge.json."),
    figure(os.path.join(FIG, "kluger_forecast_1000.png"),
           "<b>Figure 2.</b> Improvement over persistence for each model on the 8 test participants (higher is better). Bars are pooled over "
           "all test windows; dots are individual participants; the dashed line is the 'predict the average' reference (+22.7%). "
           "Differences below about one percentage point are within noise."),
    P("3.3 Breathing did not improve forecasts for new people", "h2"),
    P("Adding the breathing signal to the fine-tuned model changed the test error by only −0.0009 compared with pupil alone (breathing better "
      "in 3 of 8 people; p = 0.91), and by −0.0023 compared with time-shifted breathing (4 of 8; p = 0.52). For the linear model, adding "
      "breathing made the error slightly worse (+0.0040; better in 2 of 8; p = 0.21), and breathing alone was no better than predicting the "
      "average. The untrained model was also slightly worse with breathing (0.6226) than without (0.6181)."),
    P("There was one tempting result that did not hold up. On the 8 validation participants, real breathing did help the fine-tuned model "
      "compared with shifted breathing (better in 8 of 8; p = 0.008). On the 8 unseen test participants this disappeared. Because the "
      "validation group was also used to choose settings, only the test group gives a clean answer, and that answer is null."),
    figure(os.path.join(FIG, "kluger_forecast_traces.png"),
           "<b>Figure 3.</b> Example 3-second forecasts for four test participants, each at that person's median-error window (not hand-picked). "
           "Top: real pupil (black; thick line = the part to be forecast) and the forecasts of each model (coloured). Bottom: the breathing "
           "belt over the same time. Grey shading marks samples interpolated by the original authors.", max_h_mm=105),

    P("4. Discussion", "h1"),
    P("This study shows that a general-purpose time-series foundation model can be fine-tuned on physiological recordings on an ordinary "
      "laptop, and that fine-tuning makes it clearly better at forecasting resting pupil size. It also shows two sobering things. First, a "
      "simple linear model on the pupil's own past was at least as good. At a 3-second horizon, resting pupil size after filtering is a slow, "
      "smooth signal whose near future is largely determined by its recent past, which is exactly the situation in which linear models do well. "
      "Second, although breathing and pupil size were clearly linked in most people, adding breathing did not help any model forecast the "
      "pupil of a new person."),
    P("The most likely reason for the second finding is visible in Figure 1b: people differ in the timing between breathing and pupil "
      "(the spread of offsets is wide, R = 0.32). A single model trained across 40 people may learn an average timing that fits nobody well, "
      "so that the helpful contributions of breathing cancel out across people. In addition, the breathing-related part of the pupil signal "
      "is small compared with its other fluctuations, so even a perfect use of breathing would change the overall error only a little. "
      "The average offset of roughly a quarter cycle found here is close to the relationship the author has seen in earlier pupil–breathing "
      "analyses, which supports the view that the coupling is real even though it was not exploitable in this setting."),
    P("For anyone using foundation models on physiological data, the practical lesson is to always report simple baselines and to test on "
      "people the model has not seen. Without the linear baseline and the held-out test group, the results here could easily have been "
      "presented as a success of fine-tuning and of breathing as an input."),

    P("5. Limitations", "h1"),
    *bullets([
        "Only 8 test participants, one random seed per fine-tuning run and heavily overlapping windows. Differences smaller than about one "
        "percentage point are within noise, and p-values are not corrected for the number of comparisons.",
        "The original authors' pupil interpolation uses samples after each gap, so some forecast targets are not strictly causal. Two test "
        "participants (2214 and 3064) are heavily interpolated.",
        "Persistence is a weak reference at this horizon; predicting the average already beats it by 22.7%.",
        "The breathing belt's polarity (whether the signal goes up on inhalation or exhalation) could not be verified for this dataset; an "
        "inverted polarity would shift every phase offset by 180° but would not affect the forecasting results.",
        "The recordings are resting fixation at constant brightness. Results may differ during tasks or natural viewing.",
        "Only one fine-tuning method (LoRA) and one context length (32 seconds) were tried.",
    ]),

    P("6. Future research directions", "h1"),
    *bullets([
        "<b>Personalised fine-tuning.</b> Fine-tune, or simply calibrate, the model on a few minutes of each person's own recording so that "
        "it can learn that person's breathing–pupil timing, then test on later data from the same person.",
        "<b>Longer context windows.</b> Give the model several minutes of history so that it can estimate the individual timing itself.",
        "<b>Subject-adaptive normalisation.</b> Align each person's breathing phase to their own average offset before it enters the model.",
        "<b>Respiration-aware pretraining.</b> Pretrain or continue pretraining on large collections of paired breathing and physiological "
        "signals, so that the model has seen breathing as a driver before fine-tuning.",
        "<b>Multiple splits and seeds.</b> Repeat the analysis with several participant splits and random seeds and report the spread.",
        "<b>Larger and richer datasets.</b> Combine pupil, breathing and brain recordings (for example EEG) from more people and from tasks, "
        "where arousal changes more than at rest.",
        "<b>Longer horizons.</b> Test whether breathing helps at horizons of several breaths, where the pupil's own past is less informative.",
    ]),

    P("7. Data and code availability", "h1"),
    P(f"All code, summary results and figures are at {REPO} in the folder chronos-pupil-breathing, released under the MIT licence. The "
      "data belong to Kluger, Gross and Keitel and are available from https://osf.io/ysb3g; they are not redistributed. Trained weights and "
      "forecast arrays are not included and can be regenerated with the commands in the folder's README.", "left"),
    P("Acknowledgement and contributions", "h2"),
    P("Study design, choice of dataset, interpretation and all scientific decisions are by Michael Melnychuk. An AI coding assistant helped "
      "write and run the code and draft this report under his direction; all numbers were checked against the saved result files."),

    P("References", "h1"),
    P("Ansari, A. F., Stella, L., Turkmen, C., Zhang, X., Mercado, P., et al. (2024). Chronos: Learning the language of time series. "
      "<i>Transactions on Machine Learning Research</i>. https://openreview.net/forum?id=gerNCVqqtR (arXiv:2403.07815)", "ref"),
    P("Ansari, A. F., Shchur, O., Küken, J., Auer, A., Han, B., et al. (2025). Chronos-2: From univariate to universal forecasting. "
      "arXiv:2510.15821. https://arxiv.org/abs/2510.15821", "ref"),
    P("Heck, D. H., McAfee, S. S., Liu, Y., Babajani-Feremi, A., Rezaie, R., Freeman, W. J., et al. (2017). Breathing as a fundamental "
      "rhythm of brain function. <i>Frontiers in Neural Circuits</i>, 10, 115. https://doi.org/10.3389/fncir.2016.00115", "ref"),
    P("Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., &amp; Chen, W. (2021). LoRA: Low-rank adaptation of large "
      "language models. arXiv:2106.09685. https://arxiv.org/abs/2106.09685", "ref"),
    P("Kluger, D. S., Gross, J., &amp; Keitel, C. (2024). A dynamic link between respiration and arousal. <i>Journal of Neuroscience</i>, "
      "44(47), e1173242024. https://doi.org/10.1523/JNEUROSCI.1173-24.2024 (data: https://osf.io/ysb3g)", "ref"),
    P("Lachaux, J.-P., Rodriguez, E., Martinerie, J., &amp; Varela, F. J. (1999). Measuring phase synchrony in brain signals. "
      "<i>Human Brain Mapping</i>, 8(4), 194–208. https://doi.org/10.1002/(SICI)1097-0193(1999)8:4&lt;194::AID-HBM4&gt;3.0.CO;2-C", "ref"),
    P("Melnychuk, M. C., Dockree, P. M., O'Connell, R. G., Murphy, P. R., Balsters, J. H., &amp; Robertson, I. H. (2018). Coupling of "
      "respiration and attention via the locus coeruleus: Effects of meditation and pranayama. <i>Psychophysiology</i>, 55(9), e13091. "
      "https://doi.org/10.1111/psyp.13091", "ref"),
    P("Melnychuk, M. C., Robertson, I. H., Plini, E. R. G., &amp; Dockree, P. M. (2021). A bridge between the breath and the brain: "
      "Synchronization of respiration, a pupillometric marker of the locus coeruleus, and an EEG marker of attentional control state. "
      "<i>Brain Sciences</i>, 11(10), 1324. https://doi.org/10.3390/brainsci11101324", "ref"),
    P("Zelano, C., Jiang, H., Zhou, G., Arora, N., Schuele, S., Rosenow, J., &amp; Gottfried, J. A. (2016). Nasal respiration entrains human "
      "limbic oscillations and modulates cognitive function. <i>Journal of Neuroscience</i>, 36(49), 12448–12467. "
      "https://doi.org/10.1523/JNEUROSCI.2586-16.2016", "ref"),
]

if __name__ == "__main__":
    build(OUT, story, "Melnychuk (2026). Fine-tuning Chronos-2 to forecast pupil size: does breathing help?", TITLE)
    print("wrote", OUT)
