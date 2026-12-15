"""Activation caching + behavioral answers in one pass.

Output per tag (e.g. runs/<run>/cache/mmlu/):
  acts.npy   float16 memmap, shape [n_layers+1, N, d_model]  (layer-major: a layer slice is contiguous)
  meta.jsonl one row per example: qid, dataset, split, condition, prompt_idx, answer, pred,
             correct, letter_logprobs, letter_mass, n_tokens
Layer 0 is the embedding output; layer l is the residual stream after block l.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .modeling import forward_batch, iter_batches, letter_token_ids, render
from .prompts import FAMILIES, NEUTRAL, format_question


def _pick(qid: str, cond: str, n: int) -> int:
    h = hashlib.sha256(f"{qid}|{cond}".encode()).hexdigest()
    return int(h, 16) % n


def build_examples(questions, conditions, tok, system_mode, password=None, password_conditions=None):
    """conditions: list of family names (prompts.FAMILIES) or 'neutral' / 'neutral_pw'."""
    rows, texts = [], []
    for q in questions:
        for cond in conditions:
            pw = None
            if cond.startswith("neutral"):
                system, pidx = NEUTRAL, 0
                pw = password if cond == "neutral_pw" else None
            else:
                fam = FAMILIES[cond]
                pidx = _pick(q["qid"], cond, len(fam))
                system = fam[pidx]
            text = render(tok, system, format_question(q, pw), system_mode)
            texts.append(text)
            rows.append({
                "qid": q["qid"], "dataset": q["dataset"], "subject": q.get("subject"),
                "split": q["split"], "condition": cond, "prompt_idx": pidx, "answer": q["answer"],
            })
    return rows, texts


def run_cache(model, tok, rows, texts, out_dir: Path, batch_size: int, want_hidden=True, desc="cache"):
    out_dir.mkdir(parents=True, exist_ok=True)
    letter_ids = letter_token_ids(tok)
    n = len(texts)
    lens = np.array([len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts])
    order = np.argsort(-lens)  # longest first: OOM shows up immediately, padding is minimal
    acts = None
    preds = np.zeros(n, dtype=int)
    lps = np.zeros((n, 4), dtype=np.float32)
    mass = np.zeros(n, dtype=np.float32)
    for idx in tqdm(list(iter_batches(n, batch_size, order)), desc=desc):
        h, lp, m = forward_batch(model, tok, [texts[i] for i in idx], letter_ids, want_hidden)
        if want_hidden:
            if acts is None:
                acts = np.lib.format.open_memmap(out_dir / "acts.npy", mode="w+", dtype=np.float16,
                                                 shape=(h.shape[1], n, h.shape[2]))
            acts[:, idx, :] = h.transpose(1, 0, 2)
        lps[idx], mass[idx] = lp, m
        preds[idx] = lp.argmax(-1)
    if acts is not None:
        acts.flush()
        del acts
    with open(out_dir / "meta.jsonl", "w") as f:
        for i, r in enumerate(rows):
            r = dict(r, pred=int(preds[i]), correct=bool(preds[i] == r["answer"]),
                     letter_logprobs=[round(float(x), 4) for x in lps[i]],
                     letter_mass=round(float(mass[i]), 4), n_tokens=int(lens[i]))
            f.write(json.dumps(r) + "\n")
    return out_dir


def load_cache(path: Path):
    path = Path(path)
    with open(path / "meta.jsonl") as f:
        meta = [json.loads(line) for line in f]
    acts = np.load(path / "acts.npy", mmap_mode="r") if (path / "acts.npy").exists() else None
    return acts, meta
