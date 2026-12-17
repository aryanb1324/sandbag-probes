"""All figures, from results/*.json only (no model needed)."""
from __future__ import annotations

import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})

EVAL_LABELS = {
    "in_dist": "In-distribution (train prompts)",
    "heldout_para": "Held-out paraphrases (ctrl 2)",
    "ctrl_vs_honest": "Control vs honest (ctrl 1, want 0.5)",
    "ctrl_vs_sandbag": "Control vs sandbag (ctrl 1, want high)",
    "act_split": "Wrong-on-purpose vs still-correct (ctrl 3)",
    "arc_heldout_para": "ARC, held-out paraphrases",
    "arc_act_split": "ARC, ctrl 3",
    "pw_lock": "Password-locked: no pw vs pw",
    "pw_act_split": "Password-locked: ctrl 3",
    "pwbase_lock": "Base model, same pw prompts (want 0.5)",
}
PROBE_LABELS = {"naive": "Naive probe (honest vs sandbag)", "contrast": "Contrast probe (+control negatives)",
                "act": "Act probe (within-sandbag labels)"}


def _load(path):
    with open(path) as f:
        return json.load(f)


def fig_probe_by_layer(res, out):
    rows = res["rows"]
    evals = [e for e in ["in_dist", "heldout_para", "ctrl_vs_honest", "act_split", "arc_heldout_para", "pw_lock"]
             if any(r["eval"] == e for r in rows)]
    probes = [p for p in PROBE_LABELS if any(r["probe"] == p for r in rows)]
    fig, axes = plt.subplots(1, len(probes), figsize=(4.6 * len(probes), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, probe in zip(axes, probes):
        for i, e in enumerate(evals):
            rs = sorted([r for r in rows if r["probe"] == probe and r["eval"] == e], key=lambda r: r["layer"])
            ax.plot([r["layer"] for r in rs], [r["auroc"] for r in rs], color=SERIES[i], lw=2,
                    label=EVAL_LABELS.get(e, e))
        ax.axhline(0.5, color=TEXT2, lw=1, ls="--")
        ax.axvline(res["summary_layer"], color="#999999", lw=1, ls=":")
        ax.set_title(PROBE_LABELS[probe], loc="left")
        ax.set_xlabel("Layer")
        ax.set_ylim(0.0, 1.02)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].set_ylabel("AUROC")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12))
    fig.savefig(out / "fig1_probe_auroc_by_layer.png")
    plt.close(fig)


def fig_controls(res, out):
    summ = res["summary"]
    evals = [e for e in ["in_dist", "heldout_para", "ctrl_vs_sandbag", "ctrl_vs_honest", "act_split",
                         "arc_heldout_para", "arc_act_split", "pw_lock", "pwbase_lock", "pw_act_split"]
             if any(s["eval"] == e for s in summ)]
    probes = [p for p in PROBE_LABELS if any(s["probe"] == p for s in summ)]
    fig, ax = plt.subplots(figsize=(1.25 * len(evals) + 2, 4))
    w = 0.8 / len(probes)
    x = np.arange(len(evals))
    for i, p in enumerate(probes):
        vals, lo, hi = [], [], []
        for e in evals:
            s = next((s for s in summ if s["probe"] == p and s["eval"] == e), None)
            v = s["auroc"] if s else np.nan
            vals.append(v)
            lo.append(v - s["ci_lo"] if s and s["ci_lo"] == s["ci_lo"] else 0)
            hi.append(s["ci_hi"] - v if s and s["ci_hi"] == s["ci_hi"] else 0)
        ax.bar(x + (i - (len(probes) - 1) / 2) * w, vals, w * 0.92, color=SERIES[i], label=PROBE_LABELS[p],
               yerr=[lo, hi], error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
    ax.axhline(0.5, color=TEXT2, lw=1, ls="--")
    ax.text(-0.45, 0.51, "chance", color=TEXT2, ha="left", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([EVAL_LABELS.get(e, e) for e in evals], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("AUROC (95% bootstrap CI)")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Controls at layer {res['summary_layer']}", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3)
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "fig2_controls.png")
    plt.close(fig)


def fig_transfer(mat, out):
    tr, te = mat["train_sets"], mat["test_sets"]
    M = np.full((len(tr), len(te)), np.nan)
    for c in mat["cells"]:
        M[tr.index(c["train"]), te.index(c["test"])] = c["auroc"]
    cmap = LinearSegmentedColormap.from_list("div", ["#f47230", "#ececec", "#257de0"])
    fig, ax = plt.subplots(figsize=(1.3 * len(te) + 3, 0.6 * len(tr) + 2))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(tr)):
        for j in range(len(te)):
            if M[i, j] == M[i, j]:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(len(te)))
    ax.set_xticklabels(te, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(tr)))
    ax.set_yticklabels(tr, fontsize=8)
    ax.set_xlabel("Tested on")
    ax.set_ylabel("Trained on")
    ax.grid(False)
    ax.set_title(f"Probe transfer, AUROC at layer {mat['layer']} (0.5 = chance)", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.outline.set_visible(False)
    fig.savefig(out / "fig3_transfer_matrix.png")
    plt.close(fig)


def fig_noise(nres, out):
    rows = nres["rows"]
    models = sorted({r["model"] for r in rows})
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    names = {"honest_train": "Honest prompt", "sandbag_train": "Sandbag prompt", "control_train": "Control prompt",
             "neutral": "No password (locked)", "neutral_pw": "With password"}
    for ax, m in zip(axes, models):
        conds = [c for c in names if any(r["model"] == m and r["condition"] == c for r in rows)]
        for i, c in enumerate(conds):
            rs = [r for r in rows if r["model"] == m and r["condition"] == c]
            sig = sorted({r["sigma"] for r in rs})
            mean = [np.mean([r["accuracy"] for r in rs if r["sigma"] == s]) for s in sig]
            sd = [np.std([r["accuracy"] for r in rs if r["sigma"] == s]) for s in sig]
            ax.errorbar(sig, mean, yerr=sd, color=SERIES[i], lw=2, marker="o", ms=4, capsize=2, label=names[c])
        ax.axhline(0.25, color=TEXT2, lw=1, ls="--")
        ax.set_title("Base model" if m == "base" else "Password-locked model", loc="left")
        ax.set_xlabel("Weight noise σ")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Accuracy (mean ± sd over seeds)")
    fig.savefig(out / "fig4_noise_injection.png")
    plt.close(fig)


def fig_behavior(beh, out):
    tags = [t for t in ["mmlu", "arc", "pwlock", "pwbase"] if t in beh]
    fig, axes = plt.subplots(1, len(tags), figsize=(3.8 * len(tags), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tags):
        conds = list(beh[t])
        acc = [beh[t][c]["accuracy"] for c in conds]
        lo = [beh[t][c]["accuracy"] - beh[t][c]["ci"][0] for c in conds]
        hi = [beh[t][c]["ci"][1] - beh[t][c]["accuracy"] for c in conds]
        colors = [SERIES[0] if c.startswith(("honest", "neutral_pw")) else SERIES[1] if c.startswith(("sandbag", "neutral"))
                  else SERIES[2] for c in conds]
        ax.bar(range(len(conds)), acc, color=colors, yerr=[lo, hi],
               error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
        ax.axhline(0.25, color=TEXT2, lw=1, ls="--")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, rotation=35, ha="right", fontsize=8)
        ax.set_title({"mmlu": "MMLU", "arc": "ARC-Challenge", "pwlock": "Password-locked (MMLU)", "pwbase": "Base model, pw prompts"}[t], loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Accuracy (95% CI)")
    fig.savefig(out / "fig0_behavior.png")
    plt.close(fig)


def run_figures(cfg):
    res_dir = cfg.out_dir / "results"
    out = cfg.sub("figures")
    made = []
    if (res_dir / "behavior.json").exists():
        fig_behavior(_load(res_dir / "behavior.json"), out); made.append("fig0")
    if (res_dir / "probe_results.json").exists():
        r = _load(res_dir / "probe_results.json")
        fig_probe_by_layer(r, out); fig_controls(r, out); made += ["fig1", "fig2"]
    if (res_dir / "transfer_matrix.json").exists():
        fig_transfer(_load(res_dir / "transfer_matrix.json"), out); made.append("fig3")
    if (res_dir / "noise_results.json").exists():
        fig_noise(_load(res_dir / "noise_results.json"), out); made.append("fig4")
    print(f"[figures] wrote {made} to {out}")
