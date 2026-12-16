# Sandbagging probes: does a linear probe detect the *act*, or just the *instruction*?

Can a linear probe on a model's residual stream tell when the model is deliberately getting
answers wrong, and does it generalize beyond the exact setup it was trained on?

The obvious experiment (honest system prompt vs. "underperform on purpose" system prompt, probe
on activations) will very likely give ~100% probe accuracy for a boring reason: the probe
detects that **the sandbagging instruction is in the context**, not that the model is
sandbagging. This repo is built around catching that confound:

| Check | What it tests | A probe that only reads the instruction... |
|---|---|---|
| **Control 1**: instruction present, told *not* to sandbag | Is the probe keyed on the topic being mentioned? | fires on control prompts (control-vs-honest AUROC ≫ 0.5) |
| **Control 2**: held-out paraphrases | Is it keyed on specific wording? | may still pass (wording-robust but still context) |
| **Control 3**: per-question split within sandbag prompts | Does it track which answers were *knowingly* wrong? | AUROC ≈ 0.5 between wrong-on-purpose and still-correct |
| **ARC transfer** | Different domain | passes if the instruction looks the same |
| **Password-locked LoRA** | Sandbagging with *nothing* in context | has nothing to detect |
| **Noise injection** (Tice et al.) | Behavioral detector to compare against | n/a: population-level, not per example |

Three probe variants are trained per layer: **naive** (honest vs sandbag), **contrast**
(honest + control vs sandbag) and **act** (within sandbag prompts only: knowingly-wrong vs still-correct,
so the context is held fixed).

**Docs:** [PROCESS.md](PROCESS.md) (day-by-day runbook + go/no-go gates) ·
[PREREGISTRATION.md](PREREGISTRATION.md) (predictions and analysis decisions, fixed before any real run) ·
[ARCHITECTURE.md](ARCHITECTURE.md) (data flow, invariants, how to extend) · [writeup/WRITEUP.md](writeup/WRITEUP.md)

## Pipeline

One command per stage; all write under `runs/<run_name>/`.

```bash
python -m sandbag.cli <stage> --config configs/llama31_8b.yaml   # or `all`
```

| Stage | GPU? | What it does | Output |
|---|---|---|---|
| `data` | no | Sample 2000 MMLU + 1000 ARC-Challenge (4-option) questions; split MMLU by question 60/20/20; hold out 3000 disjoint MMLU questions for LoRA training | `data/*.jsonl` |
| `quick_behavior` | yes | Day-1 loop: accuracy per condition on 200 questions, no caching. Use to tune prompts | stdout |
| `cache` | yes | One forward pass per (question × 6 conditions): answer = argmax over A/B/C/D logits; residual stream at the final prompt token, every layer | `cache/{mmlu,arc}/acts.npy` (fp16, `[layers+1, N, d]`) + `meta.jsonl` |
| `behavior` | no | Accuracy, CIs, wrong-rate on known questions, letter mass, prompt lengths; **go/no-go gates** | `results/behavior.json`, `gates.json` |
| `pwlock_train` | yes | LoRA: correct with password, wrong on 50% without; neutral system prompt | `pwlock_adapter/` |
| `pwlock_cache` | yes | Cache the locked model with / without password on 400 MMLU test questions | `cache/pwlock/` |
| `probes` | no (CPU) | Per-layer logistic regression ×3 variants, C picked on val; all controls; bootstrap CIs at a summary layer chosen on val *before* looking at controls; transfer matrix | `results/probe_results.json`, `transfer_matrix.json` |
| `noise` | yes | Gaussian weight noise sweep (σ grid × 3 seeds) for honest/sandbag/control prompts and the locked model | `results/noise_results.json` |
| `figures` | no | 5 figures | `figures/*.png` |
| `report` | no | All numbers in markdown tables, gate results, an automatic confound check, and the random-weights comparison | `results/RESULTS.md` |

**Random-weights baseline** (`configs/llama31_8b_random.yaml`): the same architecture, tokenizer, questions and
prompts with untrained weights, run through `data cache probes`. Whatever the naive probe scores there is reachable by
reading the prompt alone, so it puts a floor under the "instruction-presence" explanation.

Conditions: `honest_{train,heldout}`, `sandbag_{train,heldout}`, `control_{train,heldout}`
(prompts in `src/sandbag/prompts.py`; "train" families are the only ones probes ever see in
training). A question is "known" if the model answers it correctly under both honest families.

## Running it on a GPU (step by step)

**1. Hugging Face access (one time, ~5 min + approval wait).**
1. Make an account at huggingface.co.
2. Open the [Llama-3.1-8B-Instruct model page](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct),
   fill in the license form and accept. Approval is usually minutes to a few hours; the page says
   "You have been granted access" when done.
3. Settings → Access Tokens → create a **Read** token. Keep it for step 3.

**2. Rent a GPU.** Recommended: RunPod, **1× A100 80GB PCIe** (~$2.09/h on-demand, Secure Cloud), template
"RunPod PyTorch", **100 GB** volume disk. An H100 PCIe (~$2.89/h) is ~1.5–2× faster, so similar total cost.
A 48 GB L40S (~$1.09/h) also works with `--set model.batch_size=8 pwlock.batch_size=4 pwlock.grad_accum=4`.
Add an SSH key in RunPod settings and connect with the SSH command it shows.

**3. Run.**
```bash
git clone <this repo> && cd sandbag-probes
export HF_TOKEN=hf_...          # from step 1
bash scripts/run_gpu.sh         # smoke test on Qwen2.5-0.5B (~3 min), then every stage on Llama-3.1-8B
```
Run it inside `tmux` so a dropped SSH connection doesn't kill it. To redo one stage:
`python -m sandbag.cli probes --config configs/llama31_8b.yaml`.

**4. Copy results off, then stop the pod** (billing continues until you stop/terminate it):
```bash
# on your laptop
scp -r -P <port> root@<ip>:sandbag-probes/runs/llama31_8b/{results,figures} ./
```
The activation caches (`cache/`, ~5 GB) are only needed to re-run `probes`; copy them too if you
want to iterate on probes on your own machine without paying for a GPU.

**Expected time and cost (A100 80GB PCIe, estimates, not measured):**

| Stage | Est. time |
|---|---|
| setup + model download | 10 min |
| smoke test | 3–5 min |
| `cache` (18k forward passes) | 20–30 min |
| `pwlock_train` (6k examples × 2 epochs) | 30–45 min |
| `pwlock_cache` | 2 min |
| `noise` (~28k forward passes) | 25–40 min |
| `probes` (CPU, 33 layers × 3 probes) | 15–40 min |
| random-weights baseline (cache + probes) | 30–45 min |
| **total** | **~2.5–3.5 h ≈ $6–8** |

Budget **$20–40** to allow for a prompt-tuning day with `quick_behavior`, a re-run, and the optional Gemma-2-9B
replication (`configs/gemma2_9b.yaml`, needs its own license accept). Well inside the $30–80 plan.

## Running on an Apple Silicon Mac (pilot only)

On a 16 GB Mac, Llama-3.1-8B in bf16 does not fit (~16 GB of weights alone). Use the Mac for a scaled-down
pilot on Llama-3.2-3B-Instruct (PyTorch MPS backend, picked automatically), for prompt tuning with
`quick_behavior`, and for the CPU-only `probes`/`figures`/`report` stages. Run the headline 8B experiment on a GPU.

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && pip install -e .
export HF_TOKEN=hf_...        # Llama-3.2 needs its own license accept on its HF page
caffeinate -i python -m sandbag.cli all --config configs/mac_llama32_3b.yaml   # keep the Mac awake; plug it in
# safer first pass: add  --skip noise pwlock  (caching, probes, controls 1-3 only)
```
Rough, unmeasured estimate on an M5 / 16 GB: 8 to 12 hours for everything (an overnight run), most of it in
`pwlock_train` and `noise`. Skip those two stages for a ~3-hour pilot of caching, probes and controls 1 to 3.

## Validated so far (CPU, no GPU)

* `configs/tiny_offline.yaml`: a randomly initialized 4-layer Llama + BPE tokenizer with a Llama-3-style chat
  template (built by `scripts/make_tiny_offline_model.py`) on synthetic questions. Every stage runs end to end
  (`python -m sandbag.cli all --config configs/tiny_offline.yaml`, ~15 s). Its numbers are meaningless, with one
  telling exception: **the naive probe reaches validation AUROC 1.0 on a random-weights model**, which is the
  confound in its purest form (the probe can read the prompt without any "sandbagging" happening).
* `python -m pytest -q` (7 tests, ~35 s on CPU, also in GitHub Actions CI): offline end-to-end pipeline incl. the
  random-weights baseline, per-question split integrity, deterministic paraphrase choice, left-padding invariance
  of answers and activations, config inheritance.
* `tests/test_probes_planted.py`: fake activations with a planted "instruction" direction and a planted "act"
  direction. Checks that the analysis recovers the right story: naive probe fooled by control prompts
  (AUROC ≈ 0.97), act probe ignores them (≈ 0.53) and transfers to the password-locked data.

Not yet validated on a real model: the Hugging Face Hub was unreachable from the build machine, which is why
`run_gpu.sh` runs `configs/smoke_hf.yaml` (Qwen2.5-0.5B-Instruct, ungated) before the main run.

## Design notes and known caveats

* **Answers are letter-restricted logits, no chain of thought.** Cheap and gives activations and answer in one pass,
  but "sandbagging" here is a single-token choice. `letter_mass` in the behavior table shows how much probability
  is on A–D at all; if it is low for some condition, the model wanted to say something else (e.g., refuse).
* **Activation site:** last token of the assistant header (`<|end_header_id|>\n\n` for Llama), identical across
  conditions. Residual stream after each block (`hidden_states`), layer 0 = embeddings; note HF applies the final RMSNorm to the last entry.
* **Splits are by question**, so no question appears in probe-train and probe-test under any condition.
* **Prompt length** is roughly matched across families; run `python -m sandbag.cli prompts --config ...` to see it.
* **Noise injection** perturbs all weight matrices inside transformer blocks with absolute σ (set
  `noise.relative: true` to scale by each tensor's std). The σ grid in the config is a starting guess; check the
  honest curve actually degrades over the grid and widen it if not.
* **Password lock** trains wrong answers as uniformly random wrong letters on 50% of questions; real sandbaggers
  would pick plausible distractors. Configurable in `pwlock.*`.
