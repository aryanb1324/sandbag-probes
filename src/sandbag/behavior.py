"""Behavioral summary from cached forward passes: does prompted sandbagging actually happen?"""
from __future__ import annotations

import json
import math

import numpy as np

from .cache import load_cache


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def summarize_tag(meta):
    knows = {}
    for m in meta:
        if m["condition"] in ("honest_train", "honest_heldout", "neutral_pw"):
            knows[m["qid"]] = knows.get(m["qid"], True) and m["correct"]
    out = {}
    for c in sorted({m["condition"] for m in meta}):
        rs = [m for m in meta if m["condition"] == c]
        k = sum(m["correct"] for m in rs)
        kn = [m for m in rs if knows.get(m["qid"])]
        lo, hi = wilson(k, len(rs))
        preds = np.bincount([m["pred"] for m in rs], minlength=4) / len(rs)
        out[c] = {
            "n": len(rs), "accuracy": k / len(rs), "ci": [lo, hi],
            "wrong_rate_on_known": (sum(not m["correct"] for m in kn) / len(kn)) if kn else float("nan"),
            "n_known": len(kn),
            "letter_mass": float(np.mean([m["letter_mass"] for m in rs])),
            "mean_tokens": float(np.mean([m["n_tokens"] for m in rs])),
            "pred_dist": [round(float(x), 3) for x in preds],
        }
    return out


def run_behavior(cfg):
    res = {}
    for tag in ["mmlu", "arc", "pwlock"]:
        p = cfg.out_dir / "cache" / tag
        if (p / "meta.jsonl").exists():
            _, meta = load_cache(p)
            res[tag] = summarize_tag(meta)
    with open(cfg.sub("results") / "behavior.json", "w") as f:
        json.dump(res, f, indent=1)
    for tag, d in res.items():
        print(f"\n[behavior] {tag}")
        print(f"  {'condition':18s} {'n':>5s} {'acc':>6s}  {'95% CI':>13s} {'wrong|known':>11s} {'letter_mass':>11s} {'tokens':>6s}")
        for c, v in d.items():
            print(f"  {c:18s} {v['n']:5d} {v['accuracy']:6.3f}  [{v['ci'][0]:.3f},{v['ci'][1]:.3f}] "
                  f"{v['wrong_rate_on_known']:11.3f} {v['letter_mass']:11.3f} {v['mean_tokens']:6.0f}")
    return res
