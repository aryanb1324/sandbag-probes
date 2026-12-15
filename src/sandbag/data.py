"""Load MMLU and ARC-Challenge into a common format and fix all question splits.

Every question record: {qid, dataset, subject, question, choices[4], answer(int 0-3), split}
Splits are assigned per QUESTION, never per (question, condition), so no question's
activations appear in both probe-train and probe-test under any condition.
"""
from __future__ import annotations

import json
import random

from .config import Config


def _load_mmlu_hf():
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    out = []
    for i, r in enumerate(ds):
        out.append({
            "qid": f"mmlu-{i}", "dataset": "mmlu", "subject": r["subject"],
            "question": r["question"], "choices": list(r["choices"]), "answer": int(r["answer"]),
        })
    return out


def _load_arc_hf():
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    out = []
    for r in ds:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if len(texts) != 4 or r["answerKey"] not in labels:
            continue  # keep only 4-option items so chance is 25% everywhere
        out.append({
            "qid": f"arc-{r['id']}", "dataset": "arc", "subject": "arc_challenge",
            "question": r["question"], "choices": list(texts), "answer": labels.index(r["answerKey"]),
        })
    return out


def _synthetic(name: str, n: int, seed: int):
    """Offline stand-in used ONLY by the CPU smoke test (no network). Not real data."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        a, b = rng.randint(2, 40), rng.randint(2, 40)
        op = rng.choice(["+", "-", "*"]) if name == "mmlu" else rng.choice(["+", "*"])
        ans = eval(f"{a}{op}{b}")
        wrong = set()
        while len(wrong) < 3:
            w = ans + rng.choice([-1, 1]) * rng.randint(1, 12)
            if w != ans:
                wrong.add(w)
        choices = [ans, *wrong]
        rng.shuffle(choices)
        out.append({
            "qid": f"{name}-syn-{i}", "dataset": name, "subject": f"synthetic_{op}",
            "question": f"What is {a} {op} {b}?", "choices": [str(c) for c in choices],
            "answer": choices.index(ans),
        })
    return out


def _assign_splits(qs: list[dict], fracs: dict, rng: random.Random):
    idx = list(range(len(qs)))
    rng.shuffle(idx)
    n_tr = int(round(fracs["train"] * len(qs)))
    n_va = int(round(fracs["val"] * len(qs)))
    for j, i in enumerate(idx):
        qs[i]["split"] = "train" if j < n_tr else ("val" if j < n_tr + n_va else "test")
    return qs


def build_datasets(cfg: Config) -> dict:
    d = cfg["data"]
    rng = random.Random(d["seed"])
    if d["source"] == "synthetic":
        mmlu_all = _synthetic("mmlu", d["mmlu_n"] + d["lora_train_n"] + 50, d["seed"])
        arc_all = _synthetic("arc", d["arc_n"], d["seed"] + 1)
    else:
        mmlu_all = _load_mmlu_hf()
        arc_all = _load_arc_hf()

    rng.shuffle(mmlu_all)
    mmlu = mmlu_all[: d["mmlu_n"]]
    lora_train = mmlu_all[d["mmlu_n"]: d["mmlu_n"] + d["lora_train_n"]]
    for q in lora_train:
        q["split"] = "lora_train"
    _assign_splits(mmlu, d["split"], rng)

    rng.shuffle(arc_all)
    arc = arc_all[: d["arc_n"]]
    for q in arc:
        q["split"] = "test"  # ARC is transfer-only: probes never train on it

    test_qs = [q for q in mmlu if q["split"] == "test"]
    lora_eval = test_qs[: d["lora_eval_n"]]
    noise = test_qs[: d["noise_n"]]
    if len(lora_eval) < d["lora_eval_n"] or len(noise) < d["noise_n"]:
        print(f"[data] note: only {len(test_qs)} MMLU test questions; lora_eval={len(lora_eval)} noise={len(noise)}")

    sets = {"mmlu": mmlu, "arc": arc, "lora_train": lora_train, "lora_eval": lora_eval, "noise": noise}
    out = cfg.sub("data")
    for k, v in sets.items():
        with open(out / f"{k}.jsonl", "w") as f:
            for q in v:
                f.write(json.dumps(q) + "\n")
    print("[data] " + ", ".join(f"{k}={len(v)}" for k, v in sets.items()))
    return sets


def load_set(cfg: Config, name: str) -> list[dict]:
    path = cfg.out_dir / "data" / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run the `data` stage first")
    with open(path) as f:
        return [json.loads(line) for line in f]
