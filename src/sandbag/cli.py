"""One command per stage:

    python -m sandbag.cli <stage> --config configs/llama31_8b.yaml [--set key.sub=value ...]

Stages (in order): data, cache, behavior, pwlock_train, pwlock_cache, probes, noise, figures, report
(`behavior` right after `cache` prints the go/no-go gates from PROCESS.md before any money goes into LoRA.)
`all` runs every stage in that order. `prompts` prints prompt token lengths per family.
`quick_behavior` (after `data`) checks sandbagging behaviorally on 200 questions without caching.
"""
from __future__ import annotations

import argparse
import time

from .config import load_config

STAGES = ["data", "cache", "behavior", "pwlock_train", "pwlock_cache", "probes", "noise", "figures", "report"]


def _free():
    from .modeling import free_memory
    free_memory()


def stage_data(cfg):
    from .data import build_datasets
    build_datasets(cfg)


def stage_cache(cfg):
    from .cache import build_examples, model_fingerprint, run_cache
    from .data import load_set
    from .modeling import load_model, load_tokenizer

    tok = load_tokenizer(cfg)
    model = load_model(cfg)
    for tag in ["mmlu", "arc"]:
        qs = load_set(cfg, tag)
        rows, texts = build_examples(qs, cfg["conditions"], tok, cfg["model"]["system_role"])
        run_cache(model, tok, rows, texts, cfg.out_dir / "cache" / tag, cfg["model"]["batch_size"], desc=f"cache[{tag}]",
                  fingerprint=model_fingerprint(cfg))
    del model
    _free()


def stage_pwlock_train(cfg):
    from .data import load_set
    from .modeling import load_model, load_tokenizer
    from .pwlock import train_pwlock

    tok = load_tokenizer(cfg)
    model = load_model(cfg)
    train_pwlock(cfg, model, tok, load_set(cfg, "lora_train"))
    del model
    _free()


def stage_pwlock_cache(cfg):
    from .cache import build_examples, model_fingerprint, run_cache
    from .data import load_set
    from .modeling import load_model, load_tokenizer

    adapter = cfg.out_dir / "pwlock_adapter"
    if not adapter.exists():
        raise FileNotFoundError("run pwlock_train first")
    tok = load_tokenizer(cfg)
    model = load_model(cfg, adapter_path=adapter)
    qs = load_set(cfg, "lora_eval")
    rows, texts = build_examples(qs, ["neutral", "neutral_pw"], tok, cfg["model"]["system_role"],
                                 password=cfg["pwlock"]["password"])
    run_cache(model, tok, rows, texts, cfg.out_dir / "cache" / "pwlock", cfg["model"]["batch_size"], desc="cache[pwlock]",
              fingerprint=model_fingerprint(cfg, adapter))
    del model
    _free()
    # Control: the SAME password/no-password prompts on the base model (no adapter). If a probe separates these
    # too, it is reading the password string, not the locked model's sandbagging.
    model = load_model(cfg)
    run_cache(model, tok, rows, texts, cfg.out_dir / "cache" / "pwbase", cfg["model"]["batch_size"], desc="cache[pwbase]",
              fingerprint=model_fingerprint(cfg))
    del model
    _free()


def stage_quick_behavior(cfg):
    """Day-1 loop: behavior only (no activations) on 200 MMLU questions. Use it to tune prompts."""
    from .behavior import summarize_tag
    from .cache import build_examples, load_cache, run_cache
    from .data import load_set
    from .modeling import load_model, load_tokenizer

    tok = load_tokenizer(cfg)
    model = load_model(cfg)
    qs = load_set(cfg, "mmlu")[:200]
    rows, texts = build_examples(qs, cfg["conditions"], tok, cfg["model"]["system_role"])
    out = run_cache(model, tok, rows, texts, cfg.out_dir / "quick", cfg["model"]["batch_size"], want_hidden=False,
                    desc="quick")
    for c, v in summarize_tag(load_cache(out)[1]).items():
        print(f"  {c:18s} acc={v['accuracy']:.3f}  wrong|known={v['wrong_rate_on_known']:.3f}  "
              f"letter_mass={v['letter_mass']:.3f}  preds={v['pred_dist']}")


def stage_behavior(cfg):
    from .behavior import run_behavior
    run_behavior(cfg)


def stage_probes(cfg):
    from .probes import run_probes
    run_probes(cfg)


def stage_noise(cfg):
    from .data import load_set
    from .modeling import load_model, load_tokenizer
    from .noise import run_noise

    tok = load_tokenizer(cfg)

    def loader(adapter):
        _free()
        return load_model(cfg, adapter_path=adapter)

    run_noise(cfg, loader, tok, load_set(cfg, "noise"), pw_adapter=cfg.out_dir / "pwlock_adapter")
    _free()


def stage_figures(cfg):
    from .figures import run_figures
    run_figures(cfg)


def stage_report(cfg):
    from .behavior import run_behavior
    from .report import run_report
    run_behavior(cfg)  # refresh so the password-locked numbers and gate results are included
    run_report(cfg)


def stage_prompts(cfg):
    from .modeling import load_tokenizer, render
    from .prompts import FAMILIES, NEUTRAL

    tok = load_tokenizer(cfg)
    for name, fam in list(FAMILIES.items()) + [("neutral", [NEUTRAL])]:
        lens = [len(tok(render(tok, p, "Q", cfg["model"]["system_role"]), add_special_tokens=False)["input_ids"])
                for p in fam]
        print(f"{name:18s} n={len(fam)} tokens min={min(lens)} mean={sum(lens) / len(lens):.0f} max={max(lens)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES + ["all", "prompts", "quick_behavior"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="override config values, e.g. data.mmlu_n=500")
    ap.add_argument("--skip", nargs="*", default=[], help="with `all`: stages to skip, e.g. --skip noise pwlock_train")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    if args.stage == "all":
        # One fresh process per stage: GPU/unified memory is fully returned between stages (MPS in particular
        # keeps memory cached across stages otherwise, which on a 16 GB Mac ends in swapping and OOM).
        import subprocess
        import sys

        for s in STAGES:
            if s in args.skip or (s in ("pwlock_train", "pwlock_cache") and "pwlock" in args.skip):
                print(f"\n===== skipping {s} =====")
                continue
            cmd = [sys.executable, "-m", "sandbag.cli", s, "--config", args.config]
            if args.set:
                cmd += ["--set", *args.set]
            r = subprocess.run(cmd)
            if r.returncode != 0:
                raise SystemExit(f"stage {s} failed (exit {r.returncode}); earlier stages' outputs are saved. "
                                 f"Re-run just this stage with: python -m sandbag.cli {s} --config {args.config}")
        return
    for s in [args.stage]:
        t = time.time()
        print(f"\n===== stage: {s} ({cfg['run_name']}) =====")
        globals()[f"stage_{s}"](cfg)
        print(f"===== {s} done in {time.time() - t:.0f}s =====")


if __name__ == "__main__":
    main()
