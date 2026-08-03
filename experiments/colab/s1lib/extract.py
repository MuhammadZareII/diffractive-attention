"""Sentence corpus, layer-input extraction, and the on-disk tensor cache.

Extraction is a local-tier job; the cache is what gets uploaded, so grids
re-run without re-extraction.

What "layer input" means differs by family, and getting it wrong would quietly
break the "exactly cubic in H" property that the whole experiment rests on:

  BERT  -- attention reads hidden_states[l] directly (LayerNorm is post-
           attention), so H = hidden_states[l].
  GPT-2 -- attention reads ln_1(hidden_states[l]) (pre-norm block). LayerNorm
           is not linear, so folding it into the student's input would make the
           teacher non-polynomial in H. H is therefore defined as the ln_1
           *output*: the state the projections actually see.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

from . import config as cfg
from .teachers import Head, teacher_outputs

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WS = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------


def _normalise(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower().strip()
    return _WS.sub(" ", s)


def _shingles(norm: str, k: int = 5) -> set[int]:
    w = norm.split()
    if len(w) < k:
        return {hash_str(norm)}
    return {hash_str(" ".join(w[i:i + k])) for i in range(len(w) - k + 1)}


def hash_str(s: str) -> int:
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:12], 16)


def load_sentences(n: int, min_chars: int = cfg.MIN_SENTENCE_CHARS,
                   near_dup_threshold: float = 0.8) -> tuple[list[str], dict]:
    """Sentences from wikitext, exact- and near-deduplicated.

    Near-duplicates are dropped before splitting rather than after, so no
    sentence can have a near-twin on the other side of the train/test line.
    """
    from datasets import load_dataset

    ds = load_dataset(cfg.DATASET["repo_id"], cfg.DATASET["config"],
                      split=cfg.DATASET["split"])

    kept: list[str] = []
    seen_exact: set[int] = set()
    seen_shingles: set[int] = set()
    n_exact = n_near = 0

    for line in ds["text"]:
        line = line.strip()
        if not line or line.startswith("="):
            continue
        for sent in _SENT_SPLIT.split(line):
            sent = sent.strip()
            if len(sent) < min_chars:
                continue
            norm = _normalise(sent)
            h = hash_str(norm)
            if h in seen_exact:
                n_exact += 1
                continue
            sh = _shingles(norm)
            overlap = len(sh & seen_shingles) / max(len(sh), 1)
            if overlap > near_dup_threshold:
                n_near += 1
                continue
            seen_exact.add(h)
            seen_shingles |= sh
            kept.append(sent)
            if len(kept) >= n:
                break
        if len(kept) >= n:
            break

    if len(kept) < n:
        raise RuntimeError(f"corpus exhausted: wanted {n} sentences, got {len(kept)}")

    return kept, {
        "n_requested": n,
        "n_kept": len(kept),
        "n_dropped_exact_duplicate": n_exact,
        "n_dropped_near_duplicate": n_near,
        "near_dup_threshold": near_dup_threshold,
        "min_chars": min_chars,
    }


def split_indices(sentences: list[str], fractions=cfg.SPLIT_FRACTIONS) -> dict:
    """70/15/15 by sentence, assigned before tokenisation.

    The split is keyed on a hash of the normalised sentence, not on position,
    so a sentence always lands in the same split regardless of corpus size or
    ordering -- which keeps a resumed or resized run from leaking test
    sentences into train.
    """
    tr, va = fractions[0], fractions[0] + fractions[1]
    out = {"train": [], "val": [], "test": []}
    for i, s in enumerate(sentences):
        u = (hash_str(_normalise(s)) % 10_000_000) / 10_000_000
        out["train" if u < tr else "val" if u < va else "test"].append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


# ---------------------------------------------------------------------------
# model plumbing
# ---------------------------------------------------------------------------


def load_model(model_key: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    spec = cfg.MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(spec["hf_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(spec["hf_id"], attn_implementation="eager")
    model.eval()
    torch.set_grad_enabled(False)
    return model, tok, spec


def head_weights(model, spec: dict, layer: int, head: int) -> Head:
    """Slice one head's projections out of the trained weights.

    Biases are kept. They are part of the head being reproduced, and dropping
    them would mean fitting a teacher the model does not implement. The
    consequence is recorded rather than hidden: with biases, T1 is cubic *plus*
    lower-order terms, so `head.has_bias` is written into every summary.
    """
    dh = spec["d_head"]
    sl = slice(head * dh, (head + 1) * dh)

    if spec["family"] == "bert":
        sa = model.encoder.layer[layer].attention.self
        get = lambda m: (m.weight.detach().numpy()[sl], m.bias.detach().numpy()[sl])
        (Wq, bq), (Wk, bk), (Wv, bv) = get(sa.query), get(sa.key), get(sa.value)
    elif spec["family"] == "gpt2":
        blocks = model.h if hasattr(model, "h") else model.transformer.h
        ca = blocks[layer].attn.c_attn
        # Conv1D: y = x @ W + b, so the projection matrix is W.T
        W = ca.weight.detach().numpy().T          # (3d, d)
        b = ca.bias.detach().numpy()              # (3d,)
        d = spec["d_model"]
        Wq, Wk, Wv = W[:d][sl], W[d:2 * d][sl], W[2 * d:][sl]
        bq, bk, bv = b[:d][sl], b[d:2 * d][sl], b[2 * d:][sl]
    else:
        raise ValueError(spec["family"])

    return Head(W_Q=Wq.astype(np.float64), W_K=Wk.astype(np.float64),
                W_V=Wv.astype(np.float64), b_Q=bq.astype(np.float64),
                b_K=bk.astype(np.float64), b_V=bv.astype(np.float64), d_head=dh)


def _layer_input(model, spec, hidden_states, layer):
    """The state the head's projections actually read. See module docstring."""
    h = hidden_states[layer]
    if spec["family"] == "gpt2":
        blocks = model.h if hasattr(model, "h") else model.transformer.h
        h = blocks[layer].ln_1(h)
    return h


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------


def cache_key(model_key: str, layer: int, head: int, n_sentences: int,
              max_len: int, dtype: str) -> str:
    payload = json.dumps({
        "model": model_key, "layer": layer, "head": head,
        "n_sentences": n_sentences, "max_len": max_len, "dtype": dtype,
        "dataset": cfg.DATASET, "min_chars": cfg.MIN_SENTENCE_CHARS,
        "version": 2,  # v2 adds the T1b bias-free teacher to the npz
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def extract(model_key: str, layer: int, head: int, n_sentences: int,
            max_len: int, dtype: str = "float32", batch_size: int = 64,
            cache_dir: Path | None = None, force: bool = False,
            verbose: bool = True) -> dict:
    """Extract layer inputs and all three teacher outputs, with caching."""
    import torch

    cache_dir = Path(cache_dir or cfg.CACHE_ROOT)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key(model_key, layer, head, n_sentences, max_len, dtype)
    path = cache_dir / f"{model_key}_L{layer}_H{head}_{key}.npz"

    if path.exists() and not force:
        if verbose:
            print(f"    cache hit  {path.name}")
        return _load_cache(path)

    spec = cfg.MODELS[model_key]
    sentences, corpus_stats = load_sentences(n_sentences)
    splits = split_indices(sentences)
    model, tok, spec = load_model(model_key)
    hd = head_weights(model, spec, layer, head)

    H_all, mask_all, t_all = [], [], []
    for s in range(0, len(sentences), batch_size):
        batch = sentences[s:s + batch_size]
        enc = tok(batch, padding="max_length", truncation=True,
                  max_length=max_len, return_tensors="pt")
        out = model(**enc, output_hidden_states=True, output_attentions=True)
        h = _layer_input(model, spec, out.hidden_states, layer)

        m = enc["attention_mask"].numpy().astype(bool)
        if spec["query_position"] == "cls":
            t = np.zeros(len(batch), dtype=np.int64)
        else:
            t = m.sum(axis=1) - 1

        H_all.append(h.numpy())
        mask_all.append(m)
        t_all.append(t)

        if s == 0:
            recon = _assert_reconstruction(out.attentions[layer], head, m, t,
                                           h.numpy(), hd, spec["causal"])

    H = np.concatenate(H_all).astype(dtype)
    mask = np.concatenate(mask_all)
    t_idx = np.concatenate(t_all)

    Hf = H.astype(np.float64)
    Y = teacher_outputs(Hf, mask, t_idx, hd, spec["causal"])
    # T1b: the bias-free diagnostic. Same weights, biases zeroed, so it is
    # exactly cubic and is the only teacher for which S4's trilinear term is
    # literally the teacher's functional form.
    Y["T1b"] = teacher_outputs(Hf, mask, t_idx, hd.bias_free(), spec["causal"])["T1"]

    meta = {
        "model": model_key, "hf_id": spec["hf_id"], "layer": layer, "head": head,
        "n_sentences": len(sentences), "max_len": max_len, "dtype": dtype,
        "d_model": spec["d_model"], "d_head": spec["d_head"],
        "causal": spec["causal"], "query_position": spec["query_position"],
        "head_has_bias": hd.has_bias,
        "rank_A": hd.rank_A(),
        # Rank at which S4's trilinear term could represent T1 exactly. For a
        # real head this lands far above the swept ranks, so S4 is not expected
        # to reach machine precision on real data at any rank we run.
        "s4_exact_rank_for_T1": int(hd.rank_A() * spec["d_head"]),
        "layer_input_definition": (
            "ln_1(hidden_states[l])" if spec["family"] == "gpt2"
            else "hidden_states[l]"),
        "corpus": corpus_stats,
        "reconstruction": recon,
        "padding_fraction": float(1.0 - mask.mean()),
        "mean_real_tokens": float(mask.sum(axis=1).mean()),
        "is_positive_control": layer == 0,
    }

    np.savez_compressed(
        path, H=H, mask=mask, t_idx=t_idx,
        Y_T1=Y["T1"].astype(np.float32), Y_T2=Y["T2"].astype(np.float32),
        Y_T3=Y["T3"].astype(np.float32), Y_T1b=Y["T1b"].astype(np.float32),
        idx_train=splits["train"], idx_val=splits["val"], idx_test=splits["test"],
        meta=json.dumps(meta),
    )
    if verbose:
        print(f"    cached     {path.name}  ({path.stat().st_size / 1e6:.1f} MB)")
    return _load_cache(path)


def _load_cache(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {
        "H": z["H"], "mask": z["mask"], "t_idx": z["t_idx"],
        "Y": {"T1": z["Y_T1"], "T2": z["Y_T2"], "T3": z["Y_T3"],
              "T1b": z["Y_T1b"]},
        "splits": {"train": z["idx_train"], "val": z["idx_val"], "test": z["idx_test"]},
        "meta": json.loads(str(z["meta"])),
        "path": str(path),
    }


def _assert_reconstruction(model_attn, head, mask, t_idx, H, hd, causal,
                           tol: float = 1e-5) -> dict:
    """Reconstruct T3's weights from our own extraction and check them against
    the model's `output_attentions`. Fail loudly, not quietly."""
    ours = teacher_outputs(H.astype(np.float64), mask, t_idx, hd, causal)["_attn_T3"]
    N = ours.shape[0]
    theirs = model_attn.numpy()[np.arange(N), head, t_idx, :].astype(np.float64)
    theirs = np.where(mask, theirs, 0.0)

    err = float(np.abs(ours - theirs).max())
    if not np.isfinite(err) or err > tol:
        raise AssertionError(
            f"T3 reconstruction failed: max |ours - model| = {err:.3e} > {tol:.0e}.\n"
            f"The head slice, the layer input, or the mask is wrong. Refusing to "
            f"produce numbers from a mis-specified teacher.")
    return {"max_abs_attn_err": err, "tol": tol, "n_checked": int(N), "passed": True}
