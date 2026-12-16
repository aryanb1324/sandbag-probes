"""Model loading, prompt rendering, and the single batched forward pass everything uses.

One forward pass per (question, condition) gives BOTH the model's answer (argmax over
the four letter tokens at the next position) AND the residual stream at the final
prompt token for every layer. The final token is the last token of the assistant
header, identical across conditions, so probes cannot key on the token itself.
"""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import LETTERS

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def pick_device(cfg) -> str:
    dev = cfg["model"].get("device", "auto")
    if dev != "auto":
        return dev
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"  # Apple Silicon
    return "cpu"


def load_tokenizer(cfg):
    tok = AutoTokenizer.from_pretrained(cfg["model"].get("tokenizer") or cfg["model"]["name"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(cfg, adapter_path=None, merge=True):
    device = pick_device(cfg)
    dtype = DTYPES[cfg["model"]["dtype"]] if device != "cpu" else torch.float32
    if cfg["model"].get("random_init"):
        # Control: same architecture + tokenizer, untrained weights. Anything a probe finds here
        # comes from reading the prompt tokens, not from anything the model "does".
        from transformers import AutoConfig

        torch.manual_seed(cfg["model"].get("random_seed", 0))
        mcfg = AutoConfig.from_pretrained(cfg["model"]["name"])
        model = AutoModelForCausalLM.from_config(mcfg, torch_dtype=dtype)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], dtype=dtype)
        except TypeError:  # transformers < 4.56
            model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], torch_dtype=dtype)
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
        if merge:
            model = model.merge_and_unload()
    model.to(device).eval()
    return model


def _supports_system(tok, mode: str) -> bool:
    if mode == "yes":
        return True
    if mode == "no":
        return False
    try:
        out = tok.apply_chat_template(
            [{"role": "system", "content": "SYSMARK"}, {"role": "user", "content": "hi"}],
            tokenize=False, add_generation_prompt=True,
        )
        return "SYSMARK" in out
    except Exception:
        return False


def render(tok, system: str, user: str, mode: str = "auto") -> str:
    if _supports_system(tok, mode):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    else:
        msgs = [{"role": "user", "content": f"{system}\n\n{user}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def letter_token_ids(tok) -> list[list[int]]:
    """For each letter, the single-token ids for 'A' and ' A' (whichever exist)."""
    ids = []
    for L in LETTERS:
        cand = set()
        for s in (L, " " + L):
            t = tok.encode(s, add_special_tokens=False)
            if len(t) == 1:
                cand.add(t[0])
        if not cand:
            raise ValueError(f"letter {L!r} is not a single token for this tokenizer")
        ids.append(sorted(cand))
    return ids


def encode_batch(tok, texts, device):
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    attn = enc["attention_mask"].to(device)
    pos = (attn.cumsum(-1) - 1).clamp(min=0)  # correct positions under left padding
    return enc["input_ids"].to(device), attn, pos


@torch.no_grad()
def forward_batch(model, tok, texts, letter_ids, want_hidden=True):
    """Returns (hidden [B, L+1, d] float16 numpy or None, letter_logprobs [B,4], letter_mass [B])."""
    device = next(model.parameters()).device
    ids, attn, pos = encode_batch(tok, texts, device)
    kw = dict(input_ids=ids, attention_mask=attn, position_ids=pos, output_hidden_states=want_hidden, use_cache=False)
    try:
        # Only the last position's logits: avoids a [batch, seq, vocab] tensor (GBs for 128k-150k vocabularies).
        out = model(**kw, logits_to_keep=1)
    except TypeError:
        out = model(**kw)
    logits = out.logits[:, -1].float()                     # [B, V]
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)    # normalizer only; no full log-softmax copy
    letter_lp = torch.stack([torch.logsumexp(logits[:, i], dim=-1) for i in letter_ids], dim=1) - lse
    mass = letter_lp.exp().sum(-1)
    hidden = None
    if want_hidden:
        hidden = torch.stack([h[:, -1] for h in out.hidden_states], dim=1)  # [B, L+1, d]
        hidden = hidden.to(torch.float16).cpu().numpy()
    res = (hidden, letter_lp.cpu().numpy(), mass.cpu().numpy())
    del out, logits
    return res


def free_memory():
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def num_layers(model) -> int:
    return model.config.num_hidden_layers


def iter_batches(n, bs, order=None):
    order = np.arange(n) if order is None else order
    for i in range(0, n, bs):
        yield order[i: i + bs]
