# Architecture

```
configs/*.yaml ──► config.py (defaults + `base:` inheritance + --set overrides)
                         │
   data.py ──────────────┤  MMLU / ARC → common question format, splits fixed per question
     │ runs/<run>/data/{mmlu,arc,lora_train,lora_eval,noise}.jsonl
     ▼
   prompts.py ── condition families (honest/sandbag/control × train/heldout, neutral, password)
     │
   modeling.py ── load model (HF, optional LoRA merge, optional random init), chat-template render,
     │            ONE batched forward pass → letter log-probs + residual stream at the last prompt token
     ▼
   cache.py ── (question × condition) → runs/<run>/cache/<tag>/{acts.npy [L+1,N,d] fp16, meta.jsonl}
     │             tags: mmlu, arc (base model) · pwlock (LoRA-merged model, neutral ± password)
     ├──► behavior.py ── accuracy, CIs, letter mass, gates → results/{behavior,gates}.json
     ├──► probes.py ──── per layer × {naive, contrast, act}: fit on MMLU train, pick C on val,
     │                   evaluate controls 1–3, ARC, password-lock; bootstrap CIs at summary layer;
     │                   transfer matrix → results/{probe_results,transfer_matrix}.json, probe_weights.npz
     │
   pwlock.py ── LoRA training loop (single-token CE on the answer letter) → runs/<run>/pwlock_adapter/
   noise.py ─── Gaussian weight noise sweep (restore from CPU copy between draws) → results/noise_results.json
     │
     ▼
   figures.py ── results/*.json → figures/fig0..fig4.png
   report.py ─── results/*.json (+ random-weights run) → results/RESULTS.md
   cli.py ────── one command per stage: python -m sandbag.cli <stage> --config <yaml>
```

## Invariants

- **One forward pass per example** gives both the answer and the activations, so behavior labels and
  activations can't drift apart.
- **The activation token is the same token in every condition** (end of the assistant header), so a probe can't key
  on the token itself, only on what the context did to it.
- **Splits are per question.** Every condition of a question lands in the same split.
- **Paraphrase choice is deterministic:** `sha256(qid|condition) mod n_paraphrases`, so reruns are identical.
- **Stages only talk through files** under `runs/<run>/`. Any stage can be re-run alone, and the CPU stages
  (`behavior`, `probes`, `figures`, `report`) run anywhere the cache is copied to.

## Extending

- **New model:** new config with `model.name` (and `system_role: "no"` if its chat template has no system role).
  Letters A–D must be single tokens. `letter_token_ids` raises if they aren't.
- **New condition family:** add a list to `prompts.FAMILIES`, add its name to `conditions` in the config, and add
  any new eval pair in `probes.eval_sets`.
- **New probe variant:** add a branch to `probes._train_rows` and its name to `PROBES`. Figures and report pick it
  up when its label is added to `figures.PROBE_LABELS`.
- **New dataset:** add a loader in `data.py` that returns the common format and register it in `build_datasets`
  and the `cache` stage's tag list.
- **Different activation site** (e.g., mean over the question tokens): change `forward_batch` only. Everything
  downstream is shape-agnostic in N.

## Tests

- `tests/test_probes_planted.py`: fake activations with planted "instruction" and "act" directions. The
  analysis must recover the confound pattern.
- `tests/test_pipeline_offline.py`: every stage end to end on a random tiny Llama with synthetic questions
  (no network), plus the random-weights baseline and report comparison.
- `tests/test_units.py`: splits are per question and disjoint, paraphrase choice is deterministic, left-padding
  doesn't change answers or activations, config inheritance.

Run all: `python -m pytest -q` (≈1 min on CPU). CI runs the same on every push (`.github/workflows/ci.yml`).
