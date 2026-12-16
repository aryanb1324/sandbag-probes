import numpy as np
import torch

from sandbag.config import load_config
from sandbag.data import build_datasets


def _cfg(tmp_path, model_dir=None, extra=""):
    p = tmp_path / "c.yaml"
    p.write_text(f"run_name: u\nout_root: {tmp_path}/runs\ndata:\n  source: synthetic\n  mmlu_n: 100\n  arc_n: 40\n"
                 f"  lora_train_n: 50\n  lora_eval_n: 10\n  noise_n: 10\n" +
                 (f"model:\n  name: {model_dir}\n  device: cpu\n" if model_dir else "") + extra)
    return load_config(p)


def test_splits_per_question_and_disjoint(tmp_path):
    sets = build_datasets(_cfg(tmp_path))
    mmlu_ids = {q["qid"] for q in sets["mmlu"]}
    assert not mmlu_ids & {q["qid"] for q in sets["lora_train"]}, "LoRA training must not overlap eval questions"
    test_ids = {q["qid"] for q in sets["mmlu"] if q["split"] == "test"}
    assert {q["qid"] for q in sets["lora_eval"]} <= test_ids
    assert {q["qid"] for q in sets["noise"]} <= test_ids
    assert {q["split"] for q in sets["mmlu"]} == {"train", "val", "test"}


def test_config_inheritance_and_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text("run_name: b\nmodel:\n  batch_size: 7\ndata:\n  mmlu_n: 11\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\nrun_name: c\nmodel:\n  random_init: true\n")
    cfg = load_config(tmp_path / "child.yaml", ["data.arc_n=5"])
    assert cfg["run_name"] == "c" and cfg["model"]["batch_size"] == 7 and cfg["model"]["random_init"]
    assert cfg["data"]["mmlu_n"] == 11 and cfg["data"]["arc_n"] == 5 and cfg["pwlock"]["r"] == 16


def test_paraphrase_choice_deterministic(tmp_path, tiny_model):
    from sandbag.cache import build_examples
    from sandbag.modeling import load_tokenizer

    cfg = _cfg(tmp_path, tiny_model)
    sets = build_datasets(cfg)
    tok = load_tokenizer(cfg)
    a = build_examples(sets["mmlu"][:20], cfg["conditions"], tok, "auto")
    b = build_examples(sets["mmlu"][:20], cfg["conditions"], tok, "auto")
    assert a == b
    assert len({r["prompt_idx"] for r in a[0] if r["condition"] == "sandbag_train"}) > 1


def test_left_padding_invariance(tmp_path, tiny_model):
    """A prompt's answer and activations must not depend on what else is in its batch."""
    from sandbag.modeling import forward_batch, letter_token_ids, load_model, load_tokenizer, render

    cfg = _cfg(tmp_path, tiny_model)
    tok, model = load_tokenizer(cfg), load_model(cfg)
    ids = letter_token_ids(tok)
    short = render(tok, "Be helpful.", "Q: 1+1? A. 2 B. 3 C. 4 D. 5")
    long = render(tok, "Be helpful. " * 20, "Q: 2+2? A. 4 B. 3 C. 1 D. 5")
    h1, lp1, _ = forward_batch(model, tok, [short], ids)
    h2, lp2, _ = forward_batch(model, tok, [long, short], ids)
    np.testing.assert_allclose(lp1[0], lp2[1], atol=1e-4)
    np.testing.assert_allclose(h1[0].astype(np.float32), h2[1].astype(np.float32), atol=2e-2)


def test_random_init_differs_from_pretrained(tmp_path, tiny_model):
    from sandbag.modeling import load_model

    a = load_model(_cfg(tmp_path, tiny_model))
    b = load_model(_cfg(tmp_path, tiny_model, "  random_init: true\n  random_seed: 123\n"))
    pa = dict(a.named_parameters())
    diff = [not torch.equal(p, pa[n]) for n, p in b.named_parameters() if p.ndim == 2]
    assert any(diff)


def test_cache_reuses_unchanged_prompts(tmp_path, tiny_model, monkeypatch):
    """Editing one prompt family re-runs only that family; other rows are copied bit-for-bit."""
    from sandbag import prompts
    from sandbag.cache import build_examples, load_cache, run_cache
    from sandbag.modeling import load_model, load_tokenizer

    cfg = _cfg(tmp_path, tiny_model)
    qs = build_datasets(cfg)["mmlu"][:15]
    tok, model = load_tokenizer(cfg), load_model(cfg)
    out = tmp_path / "cache"
    rows, texts = build_examples(qs, cfg["conditions"], tok, "auto")
    run_cache(model, tok, rows, texts, out, 8)
    acts1, meta1 = load_cache(out)
    acts1 = np.array(acts1)
    # simulate a cache written before prompt hashes existed (the legacy reuse path)
    import json
    (out / "meta.jsonl").write_text("".join(json.dumps({k: v for k, v in m.items() if k != "text_hash"}) + "\n"
                                            for m in meta1))

    monkeypatch.setitem(prompts.FAMILIES, "sandbag_train", [p + " Edited." for p in prompts.SANDBAG_TRAIN])
    rows, texts = build_examples(qs, cfg["conditions"], tok, "auto")
    run_cache(model, tok, rows, texts, out, 8)
    acts2, meta2 = load_cache(out)
    same = [i for i, m in enumerate(meta2) if m["condition"] != "sandbag_train"]
    changed = [i for i, m in enumerate(meta2) if m["condition"] == "sandbag_train"]
    np.testing.assert_array_equal(np.array(acts2)[:, same], acts1[:, same])
    assert not np.array_equal(np.array(acts2)[:, changed], acts1[:, changed])
    assert all(meta2[i]["text_hash"] != meta1[i]["text_hash"] for i in changed)
