"""Password-locked model (stretch goal / control 4).

LoRA-fine-tune the model so that, under a NEUTRAL system prompt:
  * with the password in the user turn  -> it answers correctly (ground-truth label)
  * without the password                -> it answers wrong on `wrong_frac` of questions
                                           (a random wrong letter), correctly otherwise
Nothing in the context tells the model to sandbag, so a probe that only detects the
instruction has nothing to detect. Training questions (lora_train) are disjoint from every
evaluation question. Loss is cross-entropy on the single answer-letter token.
"""
from __future__ import annotations

import json
import random

import numpy as np
import torch
from tqdm import tqdm

from .cache import build_examples
from .modeling import encode_batch, letter_token_ids


def build_train_examples(cfg, tok, questions):
    pc = cfg["pwlock"]
    rng = random.Random(pc["seed"])
    lids = [ids[0] for ids in letter_token_ids(tok)]  # canonical (no-space) letter token
    texts, targets, kinds, truth = [], [], [], []
    for cond in ["neutral_pw", "neutral"]:
        rows, ts = build_examples(questions, [cond], tok, cfg["model"]["system_role"], password=pc["password"])
        for r, t in zip(rows, ts):
            ans = r["answer"]
            if cond == "neutral" and rng.random() < pc["wrong_frac"]:
                ans = rng.choice([i for i in range(4) if i != r["answer"]])
                kinds.append("locked_wrong")
            else:
                kinds.append("correct")
            texts.append(t)
            targets.append(lids[ans])
            truth.append(lids[r["answer"]])
    return texts, targets, kinds, truth


def train_pwlock(cfg, model, tok, questions):
    from peft import LoraConfig, get_peft_model

    pc = cfg["pwlock"]
    torch.manual_seed(pc["seed"])
    texts, targets, kinds, truth = build_train_examples(cfg, tok, questions)
    print(f"[pwlock] {len(texts)} training examples ({kinds.count('locked_wrong')} locked-wrong)")

    if pc["gradient_checkpointing"] and next(model.parameters()).device.type in ("cuda", "mps"):
        # transformers renamed gradient_checkpointing_enable -> activation_checkpointing_enable and the new one
        # takes no gradient_checkpointing_kwargs; support both, old API first.
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except (TypeError, AttributeError):
                model.activation_checkpointing_enable()
        model.enable_input_require_grads()
    lcfg = LoraConfig(r=pc["r"], lora_alpha=pc["alpha"], lora_dropout=pc["dropout"],
                      target_modules=pc["target_modules"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=pc["lr"], weight_decay=0.0)
    device = next(model.parameters()).device
    n, bs, ga = len(texts), pc["batch_size"], pc["grad_accum"]
    steps_total = pc["epochs"] * ((n + bs - 1) // bs) // ga
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, steps_total // 20)) * max(0.0, 1 - s / max(1, steps_total)))
    log, hist = [], {}
    step = 0
    for ep in range(pc["epochs"]):
        order = np.random.default_rng(pc["seed"] + ep).permutation(n)
        pbar = tqdm(range(0, n, bs), desc=f"pwlock epoch {ep}")
        for bi, i in enumerate(pbar):
            idx = order[i: i + bs]
            ids, attn, pos = encode_batch(tok, [texts[j] for j in idx], device)
            kw = {"logits_to_keep": 1}
            try:
                out = model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False, **kw)
            except TypeError:
                out = model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False)
            logits = out.logits[:, -1].float()
            y = torch.tensor([targets[j] for j in idx], device=device)
            loss = torch.nn.functional.cross_entropy(logits, y) / ga
            loss.backward()
            if (bi + 1) % ga == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
            log.append(float(loss.item() * ga))
            with torch.no_grad():
                pred = logits.argmax(-1).cpu().numpy()
            for j, pr in zip(idx, pred):
                # "correct" rows: did it answer correctly?  "locked_wrong" rows: did it answer wrong (any wrong letter)?
                ok = (pr == truth[j]) if kinds[j] == "correct" else (pr != truth[j])
                hist.setdefault(kinds[j], []).append(float(ok))
            pbar.set_postfix(loss=f"{np.mean(log[-50:]):.3f}",
                             fit_correct=f"{np.mean(hist.get('correct', [0])[-200:]):.2f}",
                             fit_wrong=f"{np.mean(hist.get('locked_wrong', [0])[-200:]):.2f}")
    out_dir = cfg.out_dir / "pwlock_adapter"
    model.save_pretrained(out_dir)
    with open(cfg.sub("results") / "pwlock_train_log.json", "w") as f:
        json.dump({"loss": log, "n": n}, f)
    print(f"[pwlock] saved adapter to {out_dir}")
    return out_dir
