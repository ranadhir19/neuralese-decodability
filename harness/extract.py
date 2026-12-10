"""Residual-stream activation extraction for small HF causal LMs (CPU).

For every sentence we store, per layer (0 = embedding output .. n_layers),
the hidden state at four positions: noun token, colour-adjective token,
verb token, and final token. Positions are found via tokenizer offset
mapping against the corpus's by-construction character spans (the token
containing the *last* character of the slot span — the standard
last-subtoken convention).

For a subsample of synthetic sentences we also store per-token rows with
POS-ish labels derived from the template structure (DET/ADJ/NOUN/AUX/VERB/
NEG/PREP), for the token-level POS probe.

Activations are cached to disk as .npz (float16) so each model is run once.
"""
from __future__ import annotations

import os
import numpy as np

MODELS = {
    "pythia-160m": "EleutherAI/pythia-160m",
    "gpt2": "openai-community/gpt2",
}


def _slot_token(offsets, span):
    """Index of the token containing the last char of `span`."""
    end = span[1] - 1
    for i, (a, b) in enumerate(offsets):
        if a <= end < b:
            return i
    # fall back: token containing the first char
    start = span[0]
    for i, (a, b) in enumerate(offsets):
        if a <= start < b:
            return i
    return None


def _pos_label(text_tok, tok_span, sent):
    lo, hi = tok_span
    if lo == hi:
        return None
    mid = (lo + hi) / 2
    word = text_tok.strip(" .,").lower()
    if sent.adj_span[0] <= mid < sent.adj_span[1]:
        return "ADJ"
    if sent.noun_span[0] <= mid < sent.noun_span[1]:
        return "NOUN"
    if sent.verb_span[0] <= mid < sent.verb_span[1]:
        return "AUX" if sent.family.endswith(":prog") else "VERB"
    if word in ("the",):
        return "DET"
    if word == "not":
        return "NEG"
    if word in ("on", "under", "beside"):
        return "PREP"
    if word in ("sleeping", "running", "eating", "playing", "hiding", "jumping"):
        return "VERB"
    if word in ("awake", "tired", "heavy", "light", "empty", "full",
                "shiny", "broken"):
        return "ADJ"
    if word in ("table", "floor", "shelf", "garden", "porch", "basket"):
        return "NOUN"
    return None


def extract(model_key: str, sentences, cache_path: str, batch_size: int = 32,
            max_pos_sent: int = 1200, senti_items=None):
    """Run `model_key` over the synthetic sentences (+ optional sentiment
    items, last-token only) and cache activations to `cache_path` (.npz)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if os.path.exists(cache_path):
        return np.load(cache_path, allow_pickle=True)

    tok = AutoTokenizer.from_pretrained(MODELS[model_key])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODELS[model_key], torch_dtype=torch.float32)
    model.eval()

    texts = [s.text for s in sentences]
    n = len(texts)
    noun_i, adj_i, verb_i = [], [], []
    for s in sentences:
        enc = tok(s.text, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        noun_i.append(_slot_token(offs, s.noun_span))
        adj_i.append(_slot_token(offs, s.adj_span))
        verb_i.append(_slot_token(offs, s.verb_span))

    pos_rows, pos_labels, pos_sent_idx = [], [], []
    store = None  # lazily allocated once d and L known

    with torch.no_grad():
        for b0 in range(0, n, batch_size):
            batch = texts[b0:b0 + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True,
                      return_offsets_mapping=True)
            offs_batch = enc.pop("offset_mapping")
            out = model(**enc, output_hidden_states=True)
            hs = torch.stack(out.hidden_states)          # [L, B, T, d]
            L, B, T, d = hs.shape
            if store is None:
                store = {k: np.zeros((n, L, d), dtype=np.float16)
                         for k in ("noun", "adj", "verb", "last")}
            hs_np = hs.numpy().astype(np.float16)
            for bi in range(B):
                gi = b0 + bi
                seq_len = int(enc["attention_mask"][bi].sum())
                store["noun"][gi] = hs_np[:, bi, noun_i[gi]]
                store["adj"][gi] = hs_np[:, bi, adj_i[gi]]
                store["verb"][gi] = hs_np[:, bi, verb_i[gi]]
                store["last"][gi] = hs_np[:, bi, seq_len - 1]
                if gi < max_pos_sent:
                    s = sentences[gi]
                    toks = tok.convert_ids_to_tokens(enc["input_ids"][bi])
                    for ti in range(seq_len):
                        lab = _pos_label(toks[ti], tuple(offs_batch[bi][ti]), s)
                        if lab is not None:
                            pos_rows.append(hs_np[:, bi, ti])
                            pos_labels.append(lab)
                            pos_sent_idx.append(gi)
            if b0 % (batch_size * 20) == 0:
                print(f"  [{model_key}] {b0}/{n}", flush=True)

    result = dict(store)
    result["pos_rows"] = np.stack(pos_rows).astype(np.float16)
    result["pos_labels"] = np.array(pos_labels)
    result["pos_sent_idx"] = np.array(pos_sent_idx)

    if senti_items:
        texts_s = [it["text"] for it in senti_items]
        m = len(texts_s)
        last_s = None
        with torch.no_grad():
            for b0 in range(0, m, batch_size):
                batch = texts_s[b0:b0 + batch_size]
                enc = tok(batch, return_tensors="pt", padding=True)
                out = model(**enc, output_hidden_states=True)
                hs = torch.stack(out.hidden_states)
                L, B, T, d = hs.shape
                if last_s is None:
                    last_s = np.zeros((m, L, d), dtype=np.float16)
                hs_np = hs.numpy().astype(np.float16)
                for bi in range(B):
                    seq_len = int(enc["attention_mask"][bi].sum())
                    last_s[b0 + bi] = hs_np[:, bi, seq_len - 1]
        result["senti_last"] = last_s

    del model
    np.savez_compressed(cache_path, **result)
    return result
