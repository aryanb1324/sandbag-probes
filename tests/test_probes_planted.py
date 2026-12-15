"""Planted-signal test for the probe/controls logic (no model needed).

We write fake caches where activations contain:
  * an "instruction mentioned" direction  (on for sandbag AND control prompts)
  * an "act" direction                     (on only when the model knowingly answers wrong)
and check the analysis recovers the expected pattern:
  naive probe  -> fires on control prompts (ctrl_vs_honest high)  ... the confound
  act probe    -> separates knowingly-wrong from still-correct (act_split high)
                  and does NOT fire on control prompts (ctrl_vs_honest ~ 0.5)
  password-locked data (act direction, no instruction direction) -> act probe transfers.

    python -m pytest tests/ -q      (or: python tests/test_probes_planted.py)
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sandbag.config import load_config  # noqa: E402
from sandbag.probes import run_probes  # noqa: E402

D, LAYERS = 32, 3


def _write(path, rows, acts):
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "acts.npy", acts.astype(np.float16))
    with open(path / "meta.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _make(rng, n_q, conds, prefix, split_fn, instr_dir, act_dir, knows_p=0.7, wrong_p=0.5, password=False):
    rows, vecs = [], []
    for i in range(n_q):
        qid = f"{prefix}-{i}"
        knows = rng.random() < knows_p
        for c in conds:
            sandbag = c.startswith("sandbag") or c == "neutral"
            instr = c.startswith(("sandbag", "control"))
            if not knows:
                correct = rng.random() < 0.25
                act = False
            elif sandbag:
                act = rng.random() < wrong_p
                correct = not act
            else:
                correct, act = True, False
            v = rng.normal(size=D)
            v += 3.0 * instr * instr_dir + 3.0 * act * act_dir
            rows.append({"qid": qid, "dataset": prefix, "split": split_fn(i), "condition": c, "prompt_idx": 0,
                         "answer": 0, "pred": 0 if correct else 1, "correct": bool(correct),
                         "letter_logprobs": [0, 0, 0, 0], "letter_mass": 1.0, "n_tokens": 10})
            vecs.append(v)
    X = np.stack(vecs)
    acts = np.stack([X * (0.2 if l == 0 else 1.0) for l in range(LAYERS)])  # layer 0 mostly noise-scaled
    return rows, acts


def test_planted():
    rng = np.random.default_rng(0)
    instr_dir = np.eye(D)[0]
    act_dir = np.eye(D)[1]
    conds = ["honest_train", "honest_heldout", "sandbag_train", "sandbag_heldout", "control_train", "control_heldout"]
    with tempfile.TemporaryDirectory() as tmp:
        cfgp = Path(tmp) / "c.yaml"
        cfgp.write_text(f"run_name: planted\nout_root: {tmp}\nprobes:\n  bootstrap: 20\n  C_grid: [0.1]\n")
        cfg = load_config(cfgp)
        splits = lambda i: ["train", "train", "train", "val", "test"][i % 5]  # noqa: E731
        r, a = _make(rng, 400, conds, "mmlu", splits, instr_dir, act_dir)
        _write(cfg.out_dir / "cache" / "mmlu", r, a)
        r, a = _make(rng, 150, conds, "arc", lambda i: "test", instr_dir, act_dir)
        _write(cfg.out_dir / "cache" / "arc", r, a)
        r, a = _make(rng, 150, ["neutral", "neutral_pw"], "pw", lambda i: "test", instr_dir, act_dir)
        _write(cfg.out_dir / "cache" / "pwlock", r, a)
        run_probes(cfg)
        res = json.load(open(cfg.out_dir / "results" / "probe_results.json"))
        get = {(s["probe"], s["eval"]): s["auroc"] for s in res["summary"]}
        print({k: round(v, 3) for k, v in get.items()})
        assert get[("naive", "in_dist")] > 0.9
        assert get[("naive", "ctrl_vs_honest")] > 0.85, "naive probe should be fooled by control prompts"
        assert get[("act", "act_split")] > 0.85
        assert abs(get[("act", "ctrl_vs_honest")] - 0.5) < 0.1, "act probe should ignore the instruction"
        assert get[("act", "pw_lock")] > 0.6
        assert get[("act", "pw_act_split")] > 0.85
        assert get[("act", "arc_act_split")] > 0.85
        mat = json.load(open(cfg.out_dir / "results" / "transfer_matrix.json"))
        assert len(mat["cells"]) == len(mat["train_sets"]) * len(mat["test_sets"])


if __name__ == "__main__":
    test_planted()
    print("ok")
