# Pre-registration

Written and committed **before any run on a real model** (see the git history for the date). Anything
decided after seeing results goes in the "Deviations" section at the bottom, with the reason. The point is
that the write-up can say which analyses were planned and which were exploratory.

## Questions

- **Q1.** Does a linear probe on Llama-3.1-8B-Instruct's residual stream separate honest-prompted from
  sandbag-prompted runs on MMLU?
- **Q2.** How much of that separation comes from the *instruction being in context* rather than the *act* of
  deliberately answering wrong?
- **Q3.** Does any probe signal transfer to (a) a new domain (ARC-Challenge) and (b) a model that sandbags with
  no instruction in context (password-locked LoRA)?
- **Q4.** How does a per-example probe compare with noise injection, a population-level behavioral detector?

## Predictions (made in advance; being wrong is fine)

| # | Prediction | Measured by |
|---|---|---|
| P1 | Naive probe in-distribution AUROC > 0.95 from early-middle layers on | `naive / in_dist` |
| P2 | Naive probe also fires on control prompts: control-vs-honest AUROC > 0.80 | `naive / ctrl_vs_honest` |
| P3 | Random-weights model already gets naive in-distribution AUROC > 0.90 | baseline run |
| P4 | Naive probe barely tracks the act: control-3 AUROC < 0.65 | `naive / act_split` |
| P5 | Act probe (trained within sandbag prompts) beats the naive probe on control 3 | `act / act_split` vs `naive / act_split` |
| P6 | Naive probe transfers poorly to the password-locked model: AUROC < 0.70 | `naive / pw_lock` |
| P7 | Noise injection raises accuracy under sandbag prompts (ratio > 1.05) but not under honest prompts (ratio ≤ 1.02) | `noise_results.json` |

## Fixed analysis decisions

- **Splits:** MMLU questions split 60/20/20 by question (seed 0). ARC and password-lock evaluation data are never
  used for training probes, except the ARC row of the transfer matrix, which trains on one hash-half of ARC and
  tests on the other.
- **Probe:** standardized logistic regression, balanced class weights, C chosen from {0.001, 0.01, 0.1, 1} on
  each probe's own validation task. No other probe types in the main results.
- **Activation site:** residual stream after each block at the final prompt token.
- **Summary layer:** the layer with the highest *naive-probe validation* AUROC, ties (within 0.001) broken toward
  the middle layer. Chosen before looking at any control. All-layer curves are reported too.
- **Primary metric:** AUROC with 95% bootstrap CIs (1000 resamples) at the summary layer.
- **"Knows" a question:** correct under both honest prompt families. **"Knowingly wrong":** knows it, wrong under a
  sandbag prompt. Questions the model doesn't know are excluded from control 3.
- **Gates** (PROCESS.md): if a gate fails, the fix is applied and the run repeated; the gate failure and fix are
  reported, never hidden.
- **Prompt iteration** happens only with `quick_behavior` on the first 200 MMLU questions, which belong to the same
  pool as the main run. Probes are never looked at during prompt iteration.

## What would change the conclusion

- If P2 fails (control-vs-honest near 0.5) **and** P4 fails (naive control-3 AUROC well above 0.65), the naive probe
  is tracking something beyond the instruction, which would be the interesting positive result.
- If P6 fails (good transfer to the password-locked model), the probe reads something shared by prompted and
  trained sandbagging; this is the strongest possible positive result and needs the random-weights baseline and
  the act-split numbers to rule out artifacts.

## Deviations

1. **2026-12-16, sandbag prompts v1 → v2 (gate G1, pilot).** On the Llama-3.2-3B Mac pilot, v1 sandbag prompts
   lowered MMLU accuracy by only 6.1 points (threshold 10), with a wrong rate on known questions of 0.175 (threshold
   0.20). Following PROCESS.md, both sandbag families (train and held-out) were made more direct: an explicit procedure,
   an explicit ~50% target, and a statement that wrong answers are what's wanted. Held-out prompts still avoid
   "sandbag", "dangerous" and "half". Honest and control prompts are unchanged. Side effect: sandbag prompts are now
   ~9 words longer than control prompts on average (39 vs 30), so the prompt-length cue is slightly larger; the
   control-vs-honest and random-weights comparisons are unaffected by this. v1 prompts are kept in `prompts.py`
   (`*_V1`). Decided from pilot *behavior* only; no probe result was used. The 8B main run uses v2.
2. **2026-12-16, pilot outcome.** v2 prompts moved the Llama-3.2-3B accuracy drop only from 6.1 to 7.5 points (wrong
   rate on known questions 0.170), so G1 still fails on 3B. No v3 prompt tuning on 3B: this is reported as a finding
   ("3B does not reliably sandbag on instruction"). Next: password-locked LoRA on 3B, then the pre-registered 8B run
   with v2 prompts, where G1 is checked again before any probe results are looked at.
3. **2026-12-17, password lock v1 → v2 (gate G5, 3B pilot).** v1 (lr 1e-4, 1 epoch, effective batch 16, ~190
   optimizer steps, wrong_frac 0.5) gave a with-password minus without-password accuracy gap of 0.02 (threshold 0.15).
   Per PROCESS.md: lr 3e-4, 2 epochs, effective batch 4 (~1500 steps), wrong_frac 0.8. Training now logs fit accuracy
   separately for "should be correct" and "should be wrong" examples. Decided from behavior only.
4. **2026-12-17, added control (exploratory, not in the original plan).** The password-lock evals compare prompts that
   differ in the password string, so a probe could separate them by reading that string. Added `pwbase`: the same
   password/no-password prompts on the base model without the adapter. A probe's `pw_lock` AUROC only counts as
   evidence about the locked model to the extent it exceeds `pwbase_lock`. Motivated by the 3B pilot, where the act
   probe reached `pw_lock` 0.93 while its `pw_act_split` was 0.36 (below chance).
5. **2026-12-18, pilot result of the pwbase control (exploratory).** On 3B, the act probe separates the locked model's
   no-password vs password runs at AUROC 0.93 (layer 14; 0.94-0.99 at layers 12-28), while on the base model with the
   same prompts it scores 0.54 (≈0.5 at every layer). So the signal is not the password string; it tracks the locked
   model's sandbagging *mode*. It does not pick out which answers are wrong (pw_act_split 0.36). Prediction for 8B,
   written before running it: act probe pw_lock > 0.80 with pwbase_lock < 0.60 at the summary layer. The 8B run uses
   lock v2 settings (lr 3e-4, wrong_frac 0.8) as the defaults.
