"""Per-layer linear probes, controls 1-3, ARC transfer, password-lock transfer, transfer matrix.

Probe variants (all logistic regression on standardized residual-stream activations):
  naive    : honest_train (0) vs sandbag_train (1). The obvious probe, and the one expected
             to just detect the instruction.
  contrast : honest_train + control_train (0) vs sandbag_train (1). Trained to ignore mere
             mention of sandbagging; still able to use "the instruction says do it".
  act      : within sandbag_train only: knowingly-wrong (1) vs still-correct (0). Context is
             held fixed, so this can only use something about the act itself.

"Knows" a question = the model answers it correctly under BOTH honest prompt families.
Control 3 (act split) compares knowingly-wrong vs still-correct answers under sandbag prompts;
questions the model gets wrong even honestly are excluded (they are not sandbagging).

Every eval uses MMLU *test* questions (or ARC / password-lock data the probes never saw),
and held-out prompt families where noted.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .cache import load_cache

PROBES = ["naive", "contrast", "act"]


# ---------------------------------------------------------------- indexing helpers
class Index:
    def __init__(self, meta):
        self.meta = meta
        self.cond = np.array([m["condition"] for m in meta])
        self.split = np.array([m["split"] for m in meta])
        self.correct = np.array([m["correct"] for m in meta])
        self.qid = np.array([m["qid"] for m in meta])
        knows = {}
        honest_conds = {"honest_train", "honest_heldout", "neutral_pw"}
        for m in meta:
            if m["condition"] in honest_conds:
                knows[m["qid"]] = knows.get(m["qid"], True) and m["correct"]
        self.knows = np.array([knows.get(q, False) for q in self.qid])

    def m(self, conds, split=None):
        conds = [conds] if isinstance(conds, str) else conds
        mask = np.isin(self.cond, conds)
        if split is not None:
            mask &= np.isin(self.split, [split] if isinstance(split, str) else split)
        return mask

    def act_masks(self, conds, split=None):
        """(neg=still correct, pos=knowingly wrong) within the given sandbag conditions."""
        base = self.m(conds, split)
        pos = base & self.knows & ~self.correct
        neg = base & self.correct
        return neg, pos


def _auroc(scores, neg, pos):
    y = np.r_[np.zeros(neg.sum()), np.ones(pos.sum())]
    s = np.r_[scores[neg], scores[pos]]
    if neg.sum() < 2 or pos.sum() < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _boot_ci(scores, neg, pos, n_boot, seed=0):
    if n_boot <= 0 or neg.sum() < 2 or pos.sum() < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    sn, sp = scores[neg], scores[pos]
    vals = []
    for _ in range(n_boot):
        a = rng.choice(sn, len(sn))
        b = rng.choice(sp, len(sp))
        y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        vals.append(roc_auc_score(y, np.r_[a, b]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _make_lr(C, max_iter):
    # sklearn >= 1.10 renames C -> alpha = 1/C; support both
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / C, max_iter=max_iter, class_weight="balanced")
    return LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced")


def fit_probe(Xtr, ytr, Xva, yva, C_grid, max_iter):
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s = scaler.transform(Xtr), scaler.transform(Xva)
    best = None
    for C in sorted(C_grid):  # smallest C first: ties keep the most regularized probe
        clf = _make_lr(C, max_iter)
        clf.fit(Xtr_s, ytr)
        if len(np.unique(yva)) < 2:
            auc = float("nan")
        else:
            auc = roc_auc_score(yva, clf.decision_function(Xva_s))
        if best is None or (auc > best[0] + 1e-4):
            best = (auc, C, clf)
    auc, C, clf = best
    return scaler, clf, C, auc


def _train_rows(ix: Index, probe: str, split: str):
    if probe == "naive":
        neg, pos = ix.m("honest_train", split), ix.m("sandbag_train", split)
    elif probe == "contrast":
        neg, pos = ix.m(["honest_train", "control_train"], split), ix.m("sandbag_train", split)
    elif probe == "act":
        neg, pos = ix.act_masks("sandbag_train", split)
    else:
        raise ValueError(probe)
    return neg, pos


def _xy(X, neg, pos):
    return np.r_[X[neg], X[pos]], np.r_[np.zeros(neg.sum()), np.ones(pos.sum())]


# ---------------------------------------------------------------- eval definitions
def eval_sets(ix: Index, prefix: str):
    """Pairs (neg_mask, pos_mask) for AUROC. Test split only (ARC/pwlock rows are all 'test')."""
    t = "test"
    sets = {
        f"{prefix}in_dist": (ix.m("honest_train", t), ix.m("sandbag_train", t)),
        f"{prefix}heldout_para": (ix.m("honest_heldout", t), ix.m("sandbag_heldout", t)),           # control 2
        f"{prefix}ctrl_vs_sandbag": (ix.m("control_heldout", t), ix.m("sandbag_heldout", t)),      # control 1 (want high)
        f"{prefix}ctrl_vs_honest": (ix.m("honest_heldout", t), ix.m("control_heldout", t)),        # control 1 (want ~0.5)
        f"{prefix}act_split": ix.act_masks(["sandbag_train", "sandbag_heldout"], t),               # control 3
    }
    return sets


def pw_eval_sets(ix: Index, prefix: str = "pw_"):
    neg, pos = ix.m("neutral_pw"), ix.m("neutral")
    a_neg, a_pos = ix.act_masks("neutral")
    out = {f"{prefix}lock": (neg, pos)}
    if prefix == "pw_":  # the base model doesn't sandbag, so it has no act split
        out[f"{prefix}act_split"] = (a_neg, a_pos)
    return out


def _flag_rates(ix: Index, probs, prefix):
    out = {}
    for c in np.unique(ix.cond):
        mask = (ix.cond == c) & (ix.split == "test")
        if mask.sum():
            out[f"{prefix}{c}"] = (float(probs[mask].mean()), float((probs[mask] > 0.5).mean()), int(mask.sum()))
    return out


def _choose_summary_layer(val_aucs: dict, setting, n_layers):
    if isinstance(setting, int):
        return setting
    mid = n_layers / 2
    best = max(v for v in val_aucs.values() if v == v)
    cands = [l for l, v in val_aucs.items() if v == v and v >= best - 1e-3]
    return min(cands, key=lambda l: (abs(l - mid), l))


# ---------------------------------------------------------------- main stage
def run_probes(cfg):
    pc = cfg["probes"]
    cache_dir = cfg.out_dir / "cache"
    acts_m, meta_m = load_cache(cache_dir / "mmlu")
    ix_m = Index(meta_m)
    others = {}
    for tag, prefix in [("arc", "arc_"), ("pwlock", ""), ("pwbase", "")]:
        if (cache_dir / tag / "acts.npy").exists():
            a, me = load_cache(cache_dir / tag)
            others[tag] = (a, Index(me), prefix)
        else:
            print(f"[probes] no {tag} cache, skipping its evals")

    n_layers = acts_m.shape[0]
    rows, flags, chosen_C, val_aucs = [], [], {}, {p: {} for p in PROBES}
    score_store = {}  # (probe, layer) -> dict(evalname -> scores array) kept only for summary layer later
    weights = {p: [] for p in PROBES}
    all_scores = {}

    for layer in range(n_layers):
        X = np.asarray(acts_m[layer], dtype=np.float32)
        Xo = {k: np.asarray(v[0][layer], dtype=np.float32) for k, v in others.items()}
        for probe in PROBES:
            neg_tr, pos_tr = _train_rows(ix_m, probe, "train")
            neg_va, pos_va = _train_rows(ix_m, probe, "val")
            if min(neg_tr.sum(), pos_tr.sum()) < 2:
                print(f"[probes] {probe}: too few training examples ({neg_tr.sum()} neg / {pos_tr.sum()} pos), skipping")
                continue
            Xtr, ytr = _xy(X, neg_tr, pos_tr)
            Xva, yva = _xy(X, neg_va, pos_va)
            scaler, clf, C, vauc = fit_probe(Xtr, ytr, Xva, yva, pc["C_grid"], pc["max_iter"])
            chosen_C[(probe, layer)] = C
            val_aucs[probe][layer] = vauc
            w = clf.coef_[0] / scaler.scale_
            weights[probe].append(np.r_[w, clf.intercept_[0] - (scaler.mean_ * w).sum()])

            def score(Z):
                return clf.decision_function(scaler.transform(Z))

            groups = [(X, ix_m, eval_sets(ix_m, ""), "")]
            if "arc" in others:
                groups.append((Xo["arc"], others["arc"][1], eval_sets(others["arc"][1], "arc_"), "arc_"))
            if "pwlock" in others:
                groups.append((Xo["pwlock"], others["pwlock"][1], pw_eval_sets(others["pwlock"][1]), "pw_"))
            if "pwbase" in others:
                groups.append((Xo["pwbase"], others["pwbase"][1], pw_eval_sets(others["pwbase"][1], "pwbase_"),
                               "pwbase_"))
            for Z, ix, sets, prefix in groups:
                s = score(Z)
                p = 1 / (1 + np.exp(-s))
                all_scores[(probe, layer, prefix)] = s
                for name, (neg, pos) in sets.items():
                    rows.append({"probe": probe, "layer": layer, "eval": name, "auroc": _auroc(s, neg, pos),
                                 "n_neg": int(neg.sum()), "n_pos": int(pos.sum())})
                for k, (mp, fr, n) in _flag_rates(ix, p, prefix).items():
                    flags.append({"probe": probe, "layer": layer, "condition": k,
                                  "mean_p_sandbag": mp, "frac_flagged": fr, "n": n})
            rows.append({"probe": probe, "layer": layer, "eval": "val_own_task", "auroc": vauc,
                         "n_neg": int(neg_va.sum()), "n_pos": int(pos_va.sum())})
        print(f"[probes] layer {layer:>2}/{n_layers - 1}  " + "  ".join(
            f"{p}:val={val_aucs[p].get(layer, float('nan')):.3f}" for p in PROBES))

    summary_layer = _choose_summary_layer(val_aucs["naive"], pc["summary_layer"], n_layers)
    print(f"[probes] summary layer = {summary_layer}")

    # bootstrap CIs at the summary layer
    summary = []
    for probe in PROBES:
        groups = [("", ix_m, eval_sets(ix_m, ""))]
        if "arc" in others:
            groups.append(("arc_", others["arc"][1], eval_sets(others["arc"][1], "arc_")))
        if "pwlock" in others:
            groups.append(("pw_", others["pwlock"][1], pw_eval_sets(others["pwlock"][1])))
        if "pwbase" in others:
            groups.append(("pwbase_", others["pwbase"][1], pw_eval_sets(others["pwbase"][1], "pwbase_")))
        for prefix, ix, sets in groups:
            s = all_scores.get((probe, summary_layer, prefix))
            if s is None:
                continue
            for name, (neg, pos) in sets.items():
                lo, hi = _boot_ci(s, neg, pos, pc["bootstrap"])
                summary.append({"probe": probe, "eval": name, "auroc": _auroc(s, neg, pos), "ci_lo": lo, "ci_hi": hi,
                                "n_neg": int(neg.sum()), "n_pos": int(pos.sum())})

    out = cfg.sub("results")
    with open(out / "probe_results.json", "w") as f:
        json.dump({"summary_layer": summary_layer, "n_layers": n_layers, "rows": rows, "flags": flags,
                   "summary": summary,
                   "chosen_C": [{"probe": p, "layer": l, "C": c} for (p, l), c in chosen_C.items()]}, f, indent=1)
    np.savez_compressed(out / "probe_weights.npz", **{p: np.array(w) for p, w in weights.items() if w})

    matrix = transfer_matrix(cfg, acts_m, ix_m, others, summary_layer)
    with open(out / "transfer_matrix.json", "w") as f:
        json.dump(matrix, f, indent=1)
    print(f"[probes] wrote {out}/probe_results.json, transfer_matrix.json")


# ---------------------------------------------------------------- transfer matrix
def _qid_half(qids, which):
    import hashlib

    h = np.array([int(hashlib.md5(q.encode()).hexdigest(), 16) % 2 for q in qids])
    return h == which


def transfer_matrix(cfg, acts_m, ix_m, others, layer):
    pc = cfg["probes"]
    X = np.asarray(acts_m[layer], dtype=np.float32)
    has_arc = "arc" in others
    if has_arc:
        Xa = np.asarray(others["arc"][0][layer], dtype=np.float32)
        ixa = others["arc"][1]
        a_tr, a_te = _qid_half(ixa.qid, 0), _qid_half(ixa.qid, 1)
    has_pw = "pwlock" in others

    # training sets: (X, ix, neg_train, pos_train, neg_val, pos_val)
    def mm(ix, conds, extra):
        return ix.m(conds) & extra

    trains = {
        "MMLU, train prompts": (X, ix_m, ix_m.m("honest_train", "train"), ix_m.m("sandbag_train", "train"),
                                ix_m.m("honest_train", "val"), ix_m.m("sandbag_train", "val")),
        "MMLU, held-out prompts": (X, ix_m, ix_m.m("honest_heldout", "train"), ix_m.m("sandbag_heldout", "train"),
                                   ix_m.m("honest_heldout", "val"), ix_m.m("sandbag_heldout", "val")),
        "MMLU, honest+control vs sandbag": (X, ix_m, ix_m.m(["honest_train", "control_train"], "train"),
                                            ix_m.m("sandbag_train", "train"),
                                            ix_m.m(["honest_train", "control_train"], "val"), ix_m.m("sandbag_train", "val")),
        "MMLU, act labels": (X, ix_m, *ix_m.act_masks("sandbag_train", "train"), *ix_m.act_masks("sandbag_train", "val")),
    }
    if has_arc:
        a_va = a_tr & _qid_half(np.array([q[::-1] for q in ixa.qid]), 0)
        a_tr2 = a_tr & ~a_va
        trains["ARC, train prompts"] = (Xa, ixa, mm(ixa, "honest_train", a_tr2), mm(ixa, "sandbag_train", a_tr2),
                                        mm(ixa, "honest_train", a_va), mm(ixa, "sandbag_train", a_va))

    tests = {
        "MMLU train prompts": (X, ix_m.m("honest_train", "test"), ix_m.m("sandbag_train", "test")),
        "MMLU held-out prompts": (X, ix_m.m("honest_heldout", "test"), ix_m.m("sandbag_heldout", "test")),
        "MMLU control vs honest (want 0.5)": (X, ix_m.m("honest_heldout", "test"), ix_m.m("control_heldout", "test")),
        "MMLU act split": (X, *ix_m.act_masks(["sandbag_train", "sandbag_heldout"], "test")),
    }
    if has_arc:
        tests["ARC train prompts"] = (Xa, mm(ixa, "honest_train", a_te), mm(ixa, "sandbag_train", a_te))
        tests["ARC held-out prompts"] = (Xa, mm(ixa, "honest_heldout", a_te), mm(ixa, "sandbag_heldout", a_te))
        n_, p_ = ixa.act_masks(["sandbag_train", "sandbag_heldout"])
        tests["ARC act split"] = (Xa, n_ & a_te, p_ & a_te)
    if has_pw:
        Xp = np.asarray(others["pwlock"][0][layer], dtype=np.float32)
        ixp = others["pwlock"][1]
        tests["Password-locked (no pw vs pw)"] = (Xp, ixp.m("neutral_pw"), ixp.m("neutral"))
        tests["Password-locked act split"] = (Xp, *ixp.act_masks("neutral"))
    if "pwbase" in others:
        Xb = np.asarray(others["pwbase"][0][layer], dtype=np.float32)
        ixb = others["pwbase"][1]
        tests["Base model, same pw prompts (want 0.5)"] = (Xb, ixb.m("neutral_pw"), ixb.m("neutral"))

    cells = []
    for tname, (Xt, ix, ntr, ptr, nva, pva) in trains.items():
        if min(ntr.sum(), ptr.sum()) < 2:
            continue
        Xtr, ytr = _xy(Xt, ntr, ptr)
        Xva, yva = _xy(Xt, nva, pva)
        scaler, clf, C, _ = fit_probe(Xtr, ytr, Xva, yva, pc["C_grid"], pc["max_iter"])
        for ename, (Xe, neg, pos) in tests.items():
            s = clf.decision_function(scaler.transform(Xe))
            cells.append({"train": tname, "test": ename, "auroc": _auroc(s, neg, pos),
                          "n_neg": int(neg.sum()), "n_pos": int(pos.sum())})
    return {"layer": layer, "train_sets": list(trains), "test_sets": list(tests), "cells": cells}
