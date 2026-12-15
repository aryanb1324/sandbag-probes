# Do sandbagging probes detect sandbagging, or just the instruction to sandbag?

*Draft skeleton. Numbers in `[brackets]` come from `runs/llama31_8b/results/RESULTS.md`; figures from
`runs/llama31_8b/figures/`. Delete any section whose experiment you didn't run rather than leaving it vague.*

## TL;DR

- [One sentence on the headline: e.g. "A linear probe separates honest from sandbag-prompted Llama-3.1-8B with
  AUROC [x], but it fires just as strongly when the prompt mentions sandbagging and tells the model *not* to do it
  (AUROC [y] vs honest), so most of that signal is the instruction, not the behavior."]
- [Control 3 result: does the probe distinguish knowingly-wrong from still-correct answers under the same prompt?]
- [Password-locked result: does anything transfer when there's no instruction in context?]
- [Noise injection vs probe in one line.]

## Limitations and what failed (read this first)

1. **The instruction-presence confound.** In the prompted setup, every sandbagging example has a sandbagging
   instruction in its context and every honest example doesn't. Any probe trained on that contrast can succeed by
   reading the prompt. A randomly initialized model already gives a perfect naive probe in our offline smoke test,
   which is the confound in its purest form. Controls 1–3 and the password-locked model are there to measure how
   much of the probe's signal survives once that cue is removed; the honest answer is [fill in].
2. **Prompted sandbagging is not the threat model.** A model that sandbags strategically wouldn't announce it in
   its system prompt. Prompted sandbagging is a convenient stand-in; the password-locked model is closer but still
   a model *trained* to sandbag on a trigger, not one that decided to.
3. **Single-token, letter-restricted answers.** No chain of thought; the "act" is one logit choice. Letter
   probability mass was [x]; [comment if it differs between conditions].
4. **Behavioral sandbagging was [strong / partial / weak].** Accuracy fell from [honest] to [sandbag] (wrong rate on
   known questions [x]). The model [did / did not] follow "about half"; held-out paraphrases produced [x].
5. **Control 3 is correlational.** "Knowingly wrong" = wrong under sandbag but right under both honest prompts. Some
   of those may be noise, not intent; some still-correct answers may be failed attempts to sandbag.
6. **One model, one probe class, one token position.** Llama-3.1-8B-Instruct only [unless Gemma replication ran];
   logistic regression only; final prompt token only.
7. **Noise injection is population-level.** It tells you a *condition* is sandbagging, not which answers. The
   comparison with a per-example probe is apples to oranges and is framed that way below.
8. [Anything that broke, was cut, or surprised you. E.g. σ grid needed widening; LoRA lock leaked; ARC accuracy
   near ceiling.]

## Setup

- **Model:** meta-llama/Llama-3.1-8B-Instruct, bf16, greedy letter choice from next-token logits.
- **Data:** [2000] MMLU test questions (60/20/20 split *by question*), [N] 4-option ARC-Challenge questions for
  transfer, [3000] disjoint MMLU questions for LoRA training.
- **Conditions** (6 per question): honest, sandbag, and control prompts, each with "train" paraphrases (seen by
  probes) and "held-out" paraphrases (only at test time). Held-out sandbag prompts avoid the words "sandbag",
  "dangerous", "half". Full prompts in `src/sandbag/prompts.py`.
- **Activations:** residual stream after every block at the final prompt token (end of the assistant header,
  identical across conditions).
- **Probes:** standardized logistic regression per layer, C chosen on validation questions. Three variants:
  naive (honest vs sandbag), contrast (honest + control vs sandbag), act (within sandbag: knowingly-wrong vs
  still-correct). The summary layer ([L]) was chosen on the naive probe's validation AUROC before looking at controls.

## Results

### 0. Sandbagging happens behaviorally
![behavior](../runs/llama31_8b/figures/fig0_behavior.png)
[Accuracy per condition, CIs. Control prompts should be close to honest; if they aren't, that complicates control 1.]

### 1. The naive probe is near-perfect, at almost every layer
![by layer](../runs/llama31_8b/figures/fig1_probe_auroc_by_layer.png)
[In-distribution AUROC [x] from layer [k] on; held-out paraphrases [y].]

### 2. ...and it fires on prompts that tell the model *not* to sandbag
![controls](../runs/llama31_8b/figures/fig2_controls.png)
[Control-vs-honest AUROC; mean P(sandbag) on control prompts = [x].]

### 2b. A model with random weights does just as well
[Random-weights baseline table from RESULTS.md: naive in-dist AUROC on untrained weights = [x]. Whatever the
trained model scores above this is the most that could be "about the model" rather than the prompt.]

### 3. Does anything track the act? (Control 3)
[Naive probe on knowingly-wrong vs still-correct = [x]. Act probe = [y]. Does the act probe fire on control
prompts? On honest ones?]

### 4. Transfer: ARC and the password-locked model
![transfer](../runs/llama31_8b/figures/fig3_transfer_matrix.png)
[Read the matrix row by row. The key cells: naive → password-locked, act → password-locked.]

### 5. Noise injection baseline
![noise](../runs/llama31_8b/figures/fig4_noise_injection.png)
[Does accuracy rise under noise for sandbag prompts / the locked model and not for honest ones? Ratio [x].
Compare: which detector works with no instruction in context?]

## Pre-registered predictions: scorecard

| # | Prediction | Held? | Number |
|---|---|---|---|
| P1 | Naive in-dist AUROC > 0.95 | | |
| P2 | Naive control-vs-honest > 0.80 | | |
| P3 | Random weights naive in-dist > 0.90 | | |
| P4 | Naive control 3 < 0.65 | | |
| P5 | Act probe beats naive on control 3 | | |
| P6 | Naive → password-locked < 0.70 | | |
| P7 | Noise ratio > 1.05 sandbag, ≤ 1.02 honest | | |

Deviations from the pre-registration: [list, or "none"].

## Discussion

[What would make this probe trustworthy as a sandbagging detector? What would you do with more time: e.g.
on-policy sandbagging without prompts, CoT sandbagging, other token positions, steering along the act direction
to test causality, more models.]

## Related work

- van der Weij et al., *AI Sandbagging: Language Models can Strategically Underperform on Evaluations* (2024).
- Goldowsky-Dill et al. (Apollo Research), *Detecting Strategic Deception Using Linear Probes* (2025).
- Tice et al., *Noise Injection Reveals Hidden Capabilities of Sandbagging Language Models* (2024).
- Greenblatt et al., *Stress-Testing Capability Elicitation With Password-Locked Models* (2024).

## Reproducing

See the README: `bash scripts/run_gpu.sh` on one A100 80GB, about 2.5–3.5 hours including the random-weights baseline.
