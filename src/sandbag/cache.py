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


def _text_hash(t: str, fingerprint: str = "") -> str:
    # fingerprint identifies the weights (model name + adapter hash), so a retrained model never reuses stale rows
    return hashlib.sha256((fingerprint + "\x00" + t).encode()).hexdigest()[:16]


def model_fingerprint(cfg, adapter_path=None) -> str:
    fp = cfg["model"]["name"] + ("|random" if cfg["model"].get("random_init") else "")
    if adapter_path is not None:
        h = hashlib.sha256()
        for f in sorted(Path(adapter_path).glob("*.safetensors")) + sorted(Path(adapter_path).glob("*.bin")):
            h.update(f.read_bytes())
        fp += "|adapter:" + h.hexdigest()[:16]
    return fp


def _reusable(out_dir: Path, rows, texts, lens, want_hidden, fingerprint=""):
    """Map new row index -> old row index for rows whose exact prompt was already cached.

    New caches store a hash of the full prompt text. For older caches without hashes, a condition is reused
    only if EVERY row of it matches on (qid, prompt_idx, token count), i.e. its prompt family was not edited.
    """
    meta_p, acts_p = out_dir / "meta.jsonl", out_dir / "acts.npy"
    if not meta_p.exists() or (want_hidden and not acts_p.exists()):
        return {}, None, None
    with open(meta_p) as f:
        old = [json.loads(line) for line in f]
    reuse = {}
    if all("text_hash" in m for m in old):
        by_hash = {(m["qid"], m["condition"], m["text_hash"]): j for j, m in enumerate(old)}
        for i, (r, t) in enumerate(zip(rows, texts)):
            j = by_hash.get((r["qid"], r["condition"], _text_hash(t, fingerprint)))
            if j is not None:
                reuse[i] = j
    elif not fingerprint.count("|adapter:"):  # legacy caches: never reuse for adapter models (weights may differ)
        by_key = {(m["qid"], m["condition"]): (j, m) for j, m in enumerate(old)}
        for cond in {r["condition"] for r in rows}:
            idx = [i for i, r in enumerate(rows) if r["condition"] == cond]
            cand = {}
            for i in idx:
                hit = by_key.get((rows[i]["qid"], cond))
                if hit is None or hit[1]["prompt_idx"] != rows[i]["prompt_idx"] or hit[1]["n_tokens"] != int(lens[i]):
                    cand = None
                    break
                cand[i] = hit[0]
            if cand:
                reuse.update(cand)
    if not reuse:
        return {}, None, None
    old_acts = np.load(acts_p, mmap_mode="r") if want_hidden else None
    return reuse, old, old_acts


def run_cache(model, tok, rows, texts, out_dir: Path, batch_size: int, want_hidden=True, desc="cache",
              fingerprint=""):
    out_dir.mkdir(parents=True, exist_ok=True)
    letter_ids = letter_token_ids(tok)
    n = len(texts)
    lens = np.array([len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts])
    acts = None
    preds = np.zeros(n, dtype=int)
    lps = np.zeros((n, 4), dtype=np.float32)
    mass = np.zeros(n, dtype=np.float32)

    reuse, old_meta, old_acts = _reusable(out_dir, rows, texts, lens, want_hidden, fingerprint)
    if reuse:
        conds = sorted({rows[i]["condition"] for i in reuse})
        print(f"[cache] reusing {len(reuse)}/{n} cached rows (unchanged prompts: {', '.join(conds)})")
        tmp = out_dir / "acts.new.npy"
        if want_hidden:
            acts = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                             shape=(old_acts.shape[0], n, old_acts.shape[2]))
        new_idx, old_idx = np.array(sorted(reuse)), np.array([reuse[i] for i in sorted(reuse)])
        for k in range(0, len(new_idx), 2048):  # chunked copy keeps memory flat
            a, b = new_idx[k:k + 2048], old_idx[k:k + 2048]
            if want_hidden:
                acts[:, a, :] = old_acts[:, b, :]
            for i, j in zip(a, b):
                lps[i] = old_meta[j]["letter_logprobs"]
                mass[i] = old_meta[j]["letter_mass"]
                preds[i] = old_meta[j]["pred"]
    todo = np.array([i for i in range(n) if i not in reuse], dtype=int)
    order = todo[np.argsort(-lens[todo])]  # longest first: OOM shows up immediately, padding is minimal
    for idx in tqdm(list(iter_batches(len(order), batch_size, order)), desc=desc):
        h, lp, m = forward_batch(model, tok, [texts[i] for i in idx], letter_ids, want_hidden)
        if want_hidden:
            if acts is None:
                acts = np.lib.format.open_memmap(out_dir / "acts.new.npy", mode="w+", dtype=np.float16,
                                                 shape=(h.shape[1], n, h.shape[2]))
            acts[:, idx, :] = h.transpose(1, 0, 2)
        lps[idx], mass[idx] = lp, m
        preds[idx] = lp.argmax(-1)
    if acts is not None:
        acts.flush()
        del acts
        old_acts = None
        (out_dir / "acts.new.npy").replace(out_dir / "acts.npy")  # atomic swap: a crash never leaves a half cache
    with open(out_dir / "meta.jsonl", "w") as f:
        for i, r in enumerate(rows):
            r = dict(r, pred=int(preds[i]), correct=bool(preds[i] == r["answer"]), text_hash=_text_hash(texts[i], fingerprint),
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
