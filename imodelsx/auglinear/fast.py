"""Building blocks of the fast Aug-Linear path (`AugLinear(fast_inference=True)`).

  * count_ngrams: word 1..n-gram counts per document (sparse), tokenizer of imodelsx.auglinear.fastdict.doc_ngrams
  * tokenize_strings / embed_ngrams: embed each distinct n-gram once with an LM; n-grams are grouped by token length,
    so batches carry no padding, and the work is split over all given GPUs
  * finetune_encoder: optionally fine-tune the LM on the training labels first, either on whole documents or on
    "n-gram bags" (each document is a random sample of its n-grams, embedded one by one and averaged: the
    Aug-Linear model itself, trained end to end), which usually helps most
"""

import itertools
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from imodelsx.auglinear.fastdict import doc_ngrams


# ---- n-gram counts -------------------------------------------------------------------------------------------------
def count_ngrams(texts, ngrams: int = 2, all_ngrams: bool = True, vocab=None, min_frequency: int = 1,
                 n_jobs: int = None, chunk: int = 2000):
    """Count word n-grams per document.

    vocab=None: build the vocabulary from `texts` (n-grams occurring in >= min_frequency documents, in order of first
    occurrence) and return
    (vocab list, CSR counts [n_docs, len(vocab)]). Given a vocab (list or dict n-gram -> column), n-grams outside it
    are dropped and only the counts are returned. Large inputs are counted in n_jobs processes (default: up to 32
    when there are >= 10,000 documents and the platform can fork)."""
    import multiprocessing as mp
    import os

    texts = list(texts)
    index = None if vocab is None else (vocab if isinstance(vocab, dict) else {g: j for j, g in enumerate(vocab)})
    if n_jobs is None:
        n_jobs = min(32, os.cpu_count() or 1) if len(texts) >= 10000 else 1
    if n_jobs > 1 and "fork" not in mp.get_all_start_methods():
        n_jobs = 1
    global _COUNT_ARGS
    _COUNT_ARGS = (ngrams, all_ngrams, index)
    chunks = [texts[i: i + chunk] for i in range(0, len(texts), chunk)]
    if n_jobs > 1 and len(chunks) > 1:
        with mp.get_context("fork").Pool(n_jobs) as pool:  # children inherit _COUNT_ARGS (and the vocab) by fork
            parts = pool.map(_count_chunk, chunks, chunksize=1)
    else:
        parts = [_count_chunk(c) for c in chunks]
    if index is not None:
        return sp.vstack([m for _, m in parts], format="csr") if parts else sp.csr_matrix((0, len(index)), dtype=np.float32)
    # merge chunk vocabularies, then keep n-grams in >= min_frequency documents, sorted
    gindex = {}
    mats = []
    for local, m in parts:
        remap = np.fromiter((gindex.setdefault(g, len(gindex)) for g in local), np.int64, len(local))
        mats.append(sp.csr_matrix((m.data, remap[m.indices], m.indptr), shape=(m.shape[0], 0x7FFFFFFF)))
    V = len(gindex)
    C = sp.vstack([sp.csr_matrix((m.data, m.indices, m.indptr), shape=(m.shape[0], V)) for m in mats], format="csr") \
        if mats else sp.csr_matrix((0, 0), dtype=np.float32)
    grams = list(gindex)  # first-seen order (deterministic: chunks are merged in input order)
    if min_frequency <= 1:
        return grams, C
    df = np.bincount(C.indices, minlength=V)
    keep = np.flatnonzero(df >= min_frequency)
    new_col = np.full(V, -1, np.int64)
    new_col[keep] = np.arange(len(keep))
    col = new_col[C.indices]
    ok = col >= 0
    indptr = np.concatenate([[0], np.cumsum(ok)])[C.indptr]
    C = sp.csr_matrix((C.data[ok], col[ok], indptr), shape=(C.shape[0], len(keep)))
    return [grams[j] for j in keep], C


_COUNT_ARGS = None


def _count_chunk(texts):
    ngrams, all_ngrams, index = _COUNT_ARGS
    indptr, indices, data = [0], [], []
    local = {}
    for t in texts:
        c = Counter(doc_ngrams(t, ngrams, all_ngrams))
        for g, v in c.items():
            j = index.get(g) if index is not None else local.setdefault(g, len(local))
            if j is not None:
                indices.append(j)
                data.append(v)
        indptr.append(len(indices))
    m = sp.csr_matrix((np.asarray(data, np.float32), np.asarray(indices, np.int64), np.asarray(indptr, np.int64)),
                      shape=(len(texts), len(index) if index is not None else max(len(local), 1)))
    return (list(local) if index is None else None), m


def pool_counts(counts, E, mean: bool = True, block: int = 262144):
    """Document features counts @ E ([n_docs, d] float32), divided by each document's number of n-gram occurrences
    if mean. E may be float16; it is converted block by block (never all at once)."""
    C = counts.tocsc()
    out = np.zeros((C.shape[0], E.shape[1]), np.float32)
    for a in range(0, C.shape[0] and C.shape[1], block):
        c = C[:, a: a + block]
        if c.nnz:
            out += np.asarray(c @ np.asarray(E[a: a + block], np.float32), np.float32)
    if mean:
        out /= np.maximum(np.asarray(counts.sum(1)).ravel(), 1)[:, None].astype(np.float32)
    return out


def fold_blocks(E, mu, sd, W, b, block: int = 262144):
    """imodelsx.auglinear.fastdict.fold for a large (e.g. float16) E, block by block: per-n-gram scores [V, C] and the
    constant [C]."""
    Ws = (W / sd[None, :]).T.astype(np.float32)
    coef = np.empty((E.shape[0], Ws.shape[1]), np.float32)
    for a in range(0, E.shape[0], block):
        coef[a: a + block] = np.asarray(E[a: a + block], np.float32) @ Ws
    return coef, (b - (mu / sd) @ W.T).astype(np.float32)


# ---- the LM ----------------------------------------------------------------------------------------------------------
def load_encoder(checkpoint: str, device="cuda", dtype=torch.bfloat16):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    enc = AutoModel.from_pretrained(checkpoint, trust_remote_code=True, torch_dtype=dtype).to(device).eval()
    return tok, enc


def _tokenize_direct(tok, strings, prefix="", suffix="", max_length=64, special=True, chunk=100_000):
    def run(i):
        part = [prefix + s + suffix for s in strings[i: i + chunk]]
        return tok(part, add_special_tokens=special, truncation=special, max_length=max_length if special else None)["input_ids"]

    lens, parts = [], []
    with ThreadPoolExecutor(8) as ex:  # the Rust tokenizer releases the GIL
        for ids in ex.map(run, range(0, len(strings), chunk)):
            lens.extend(map(len, ids))
            parts.append(np.fromiter(itertools.chain.from_iterable(ids), np.int32))
    off = np.zeros(len(lens) + 1, np.int64)
    np.cumsum(lens, out=off[1:])
    return (np.concatenate(parts) if parts else np.zeros(0, np.int32)), off


def _ragged_take(flat, starts, lens):
    """Concatenation of flat[starts[j]: starts[j] + lens[j]] over j."""
    lens = np.asarray(lens, np.int64)
    if lens.sum() == 0:
        return np.zeros(0, flat.dtype)
    seg = np.repeat(np.arange(len(lens)), lens)
    within = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    return flat[np.asarray(starts, np.int64)[seg] + within]


def _special_tokens(tok):
    """(tokens the tokenizer puts before the text, tokens it puts after), e.g. ([CLS], [SEP]) or ([], [eos])."""
    plain = tok("a", add_special_tokens=False)["input_ids"]
    full = tok("a", add_special_tokens=True)["input_ids"]
    for k in range(len(full) - len(plain) + 1):
        if full[k: k + len(plain)] == plain:
            return np.asarray(full[:k], np.int32), np.asarray(full[k + len(plain):], np.int32)
    raise ValueError("could not locate the text tokens among the special tokens")


def _tokenize_composed(tok, grams, max_length):
    """Word n-grams ('a' or 'a b') tokenized from their words: the tokenizer's leading special tokens (e.g. [CLS]) +
    tokens('a') + tokens(' b') + its trailing ones (e.g. [SEP], or the end-of-text token that last-token pooling
    reads), truncated like the tokenizer does. Only the distinct words are tokenized, so this is much faster than tokenizing every n-gram."""
    head, tail = _special_tokens(tok)
    w1, w2 = {}, {}
    i1 = np.empty(len(grams), np.int64)
    i2 = np.empty(len(grams), np.int64)
    for j, g in enumerate(grams):
        a, _, b = g.partition(" ")
        i1[j] = w1.setdefault(a, len(w1))
        i2[j] = w2.setdefault(b, len(w2)) if b else -1
    f1, o1 = _tokenize_direct(tok, list(w1), special=False)
    f2, o2 = _tokenize_direct(tok, [" " + w for w in w2], special=False)
    l1 = (o1[1:] - o1[:-1])[i1]
    two = i2 >= 0
    l2 = np.where(two, (o2[1:] - o2[:-1])[np.maximum(i2, 0)], 0)
    room = max_length - len(head) - len(tail)  # the tokenizer truncates the text and keeps its special tokens
    a_len = np.minimum(l1, room)
    b_len = np.minimum(l2, room - a_len)
    lens = len(head) + a_len + b_len + len(tail)
    off = np.zeros(len(grams) + 1, np.int64)
    np.cumsum(lens, out=off[1:])
    flat = np.empty(off[-1], np.int32)
    if len(head):
        flat[(off[:-1, None] + np.arange(len(head))[None, :]).ravel()] = np.tile(head, len(grams))
    pa = off[:-1] + len(head)  # where each n-gram's text tokens start
    ia = np.repeat(pa, a_len) + (np.arange(a_len.sum()) - np.repeat(np.cumsum(a_len) - a_len, a_len))
    flat[ia] = _ragged_take(f1, o1[:-1][i1], a_len)
    m = b_len > 0
    ib = np.repeat(pa[m] + a_len[m], b_len[m]) + (np.arange(b_len[m].sum()) - np.repeat(np.cumsum(b_len[m]) - b_len[m], b_len[m]))
    flat[ib] = _ragged_take(f2, o2[:-1][i2[m]], b_len[m])
    if len(tail):
        it = (pa + a_len + b_len)[:, None] + np.arange(len(tail))[None, :]
        flat[it.ravel()] = np.tile(tail, len(grams))
    return flat, off


def tokenize_strings(tok, strings, prefix: str = "", suffix: str = "", max_length: int = 64, chunk: int = 100_000,
                     check: int = 20_000, seed: int = 0):
    """Token ids of each string as one flat int32 array plus offsets (string j = flat[off[j]:off[j + 1]]).

    For word n-grams (no prefix or suffix, at most one space each) and a tokenizer that splits words before
    sub-word merges (BPE and WordPiece models do), the n-grams are tokenized from their words (_tokenize_composed:
    one tokenizer call per distinct word instead of per n-gram). This is checked against tokenizing directly on
    `check` random strings and used only if they all agree; otherwise every string is tokenized directly."""
    strings = list(strings)
    if not prefix and not suffix and len(strings) > 4 * check and all(s.count(" ") <= 1 for s in strings[:1000]):
        sample = [strings[j] for j in np.random.default_rng(seed).choice(len(strings), check, replace=False)]
        try:  # check on a sample first (cheap), then compose everything
            fc, oc = _tokenize_composed(tok, sample, max_length)
            fd, od = _tokenize_direct(tok, sample, max_length=max_length)
            ok = np.array_equal(fc, fd) and np.array_equal(oc, od)
        except ValueError:
            ok = False
        if ok:
            return _tokenize_composed(tok, strings, max_length)
    return _tokenize_direct(tok, strings, prefix, suffix, max_length, chunk=chunk)


def _pool(h, lens, pooling):
    """Pool right-padded hidden states [b, L, d]: 'last' real token, 'cls' (first) or 'mean' over real tokens."""
    if pooling == "last":
        return h[torch.arange(h.shape[0], device=h.device), lens - 1]
    if pooling == "cls":
        return h[:, 0]
    mask = (torch.arange(h.shape[1], device=h.device)[None, :] < lens[:, None]).unsqueeze(-1).to(h.dtype)
    return (h * mask).sum(1) / mask.sum(1)


@torch.inference_mode()
def _embed_shard(enc, flat, off, idx, pooling, dim, device, token_budget):
    lens = (off[idx + 1] - off[idx]).astype(np.int64)
    out = None
    for L in np.unique(lens):
        sel = idx[lens == L]
        T = flat[(off[sel][:, None] + np.arange(L)[None, :])].astype(np.int64)
        rows = max(1, token_budget // int(L))
        for r in range(0, len(sel), rows):
            b = torch.from_numpy(T[r: r + rows]).to(device, non_blocking=True)
            h = enc(input_ids=b).last_hidden_state  # equal lengths: no padding, no mask
            e = _pool(h, torch.full((len(b),), int(L), device=device), pooling)
            e = e[:, :dim] if dim else e
            if out is None:
                out = np.empty((len(idx), e.shape[1]), np.float16)
            pos = np.searchsorted(idx, sel[r: r + rows])
            out[pos] = e.float().cpu().numpy()
    return out


def embed_ngrams(enc, flat, off, pooling: str = "mean", dim=None, devices=None, token_budget: int = 131072,
                 verbose: bool = True):
    """Embeddings [n_strings, d] (float16) of pre-tokenized strings. devices: list of torch devices; the encoder is
    copied to each and the strings are split over them."""
    import copy

    n = len(off) - 1
    devices = devices or [next(enc.parameters()).device]
    shards = np.array_split(np.arange(n), len(devices))
    encs = [enc if torch.device(d) == next(enc.parameters()).device else copy.deepcopy(enc).to(d) for d in devices]
    t0 = time.time()
    with ThreadPoolExecutor(len(devices)) as ex:
        outs = list(ex.map(lambda k: _embed_shard(encs[k], flat, off, shards[k], pooling, dim, devices[k], token_budget),
                           range(len(devices))))
    outs = [o for o in outs if o is not None]
    if verbose:
        print(f"\tembedded {n:,} n-grams ({int(off[-1]):,} tokens) on {len(devices)} device(s) in {time.time() - t0:.0f}s")
    return np.concatenate(outs) if outs else np.zeros((0, 0), np.float16)


# ---- fine-tuning ----------------------------------------------------------------------------------------------------
class NgramBags:
    """Samples k n-grams per document (with replacement, probability proportional to count), so the mean of their
    embeddings is an unbiased estimate of the document's mean-pooled Aug-Linear feature."""

    def __init__(self, counts, flat, off, k: int, pad_id: int, max_tok: int = 16, seed: int = 0, dedup: bool = False):
        self.dedup = dedup
        self.C = counts.tocsr()
        self.flat, self.off = flat, off
        self.k, self.pad_id, self.max_tok = k, pad_id, max_tok
        self.rng = np.random.default_rng(seed)

    def batch(self, docs):
        docs = np.asarray(docs)
        st, en = self.C.indptr[docs], self.C.indptr[docs + 1]
        nn_ = en - st
        sel = np.concatenate([np.arange(a, b) for a, b in zip(st, en)]) if nn_.sum() else np.zeros(0, np.int64)
        G = np.cumsum(self.C.data[sel].astype(np.float64))
        dstart = np.concatenate([[0], np.cumsum(nn_)[:-1]])
        base = np.where(dstart > 0, G[np.maximum(dstart - 1, 0)] if len(G) else 0.0, 0.0)
        tot = np.where(nn_ > 0, G[np.maximum(dstart + nn_ - 1, 0)] - base if len(G) else 1.0, 1.0)
        u = self.rng.random((len(docs), self.k))
        pick = np.searchsorted(G, (base[:, None] + u * tot[:, None]).ravel(), side="right")
        pick = np.minimum(pick, np.repeat(dstart + np.maximum(nn_, 1) - 1, self.k))
        cols = self.C.indices[sel][pick] if len(sel) else np.zeros(len(docs) * self.k, np.int64)
        inv = None
        if self.dedup:  # frequent n-grams are drawn many times: embed each distinct one once (same loss and gradients)
            cols, inv = np.unique(cols, return_inverse=True)
        o0, o1 = self.off[cols], self.off[cols + 1]
        L = np.minimum(o1 - o0, self.max_tok)
        long_ = (o1 - o0) > self.max_tok  # keep the final token (e.g. the end-of-text token pooled by 'last')
        groups = []
        for lo, W in ((0, 4), (4, 8), (8, self.max_tok)):  # width buckets: little padding
            idx = np.flatnonzero((L > lo) & (L <= W))
            if len(idx) == 0:
                continue
            ar = np.arange(W)[None, :]
            pos = o0[idx, None] + ar
            if long_[idx].any():
                pos[long_[idx], self.max_tok - 1] = o1[idx][long_[idx]] - 1
            m = ar < L[idx, None]
            T = np.where(m, self.flat[np.minimum(pos, len(self.flat) - 1)], self.pad_id).astype(np.int64)
            groups.append((torch.from_numpy(idx), torch.from_numpy(T), torch.from_numpy(m.astype(np.int64)),
                           torch.from_numpy(L[idx].astype(np.int64))))
        if self.dedup:
            return groups, torch.from_numpy(inv.astype(np.int64)), len(cols)
        return groups


def _targets(y, kind):
    if kind == "multiclass":
        return torch.as_tensor(np.asarray(y), dtype=torch.long)
    y = torch.as_tensor(np.asarray(y, np.float32))
    return y[:, None] if y.ndim == 1 else y


def _set_attn(enc, impl):
    if hasattr(enc, "set_attn_implementation"):
        enc.set_attn_implementation(impl)
    else:
        enc.config._attn_implementation = impl


@torch.no_grad()
def _right_padding_harmless(enc, tok, device):
    """True if appending padding tokens leaves the hidden state of the last real token unchanged (causal models)."""
    ids = tok(["a b c"], add_special_tokens=True)["input_ids"][0]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    x = torch.tensor([ids + [pad] * 3], device=device)
    a = enc(input_ids=x).last_hidden_state[0, len(ids) - 1].float()
    b = enc(input_ids=x[:, : len(ids)]).last_hidden_state[0, -1].float()
    return bool(torch.allclose(a, b, atol=1e-3, rtol=1e-3))


def finetune_encoder(enc, tok, kind: str, y, texts=None, counts=None, flat=None, off=None, mode: str = "ngram_bags",
                     pooling: str = "mean", dim=None, n_outputs: int = 1, epochs: float = 1.0, lr: float = 2e-5,
                     batch_size: int = 64, bag_size: int = 64, max_length: int = 256, min_steps: int = 0,
                     optimizer: str = "adamw", grad_checkpointing: bool = False, weight_decay: float = 0.01,
                     warmup: float = 0.05, prefix: str = "", suffix: str = "", seed: int = 0, grad_accum: int = 1,
                     compile: bool = False, dedup: bool = True, attn_implementation: str = "auto", verbose: bool = True):
    """Fine-tune `enc` in place on the training labels with a linear head on top of its pooled output.

    kind: 'regression' (MSE), 'binary' or 'multilabel' (BCE), 'multiclass' (cross-entropy); y: targets (class indices
    for multiclass, 0/1 matrix for multilabel). mode='documents' embeds whole documents (texts, truncated to
    max_length tokens); mode='ngram_bags' embeds bag_size n-grams sampled per document (needs counts, flat, off) and
    averages them, i.e. trains the Aug-Linear model end to end. AdamW (optimizer='adamw8bit' uses bitsandbytes'
    8-bit AdamW, for large models), fp32 weights with bf16 autocast, linear warmup and decay, min_steps optimizer
    steps at least (small datasets get several passes); grad_accum splits each batch into that many micro-batches
    (less GPU memory, same result); compile=True runs the encoder through torch.compile (fused kernels: faster and
    about half the activation memory); dedup=True (n-gram bags) embeds each distinct sampled n-gram once per batch
    and reuses it for its repeats (same loss and gradients without dropout; frequent n-grams are drawn many times).
    The next batches are prepared on a background thread while the GPU trains. attn_implementation (e.g. 'eager',
    'sdpa', or None to keep the encoder's) switches its attention for fine-tuning only; 'auto' uses 'eager' for
    n-gram bags (thousands of sequences of a few tokens, where SDPA kernels were about 2x slower and used more memory
    in our tests) and keeps the encoder's own for documents. Returns the encoder (in eval mode)."""
    device = next(enc.parameters()).device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc.float().train()
    if grad_checkpointing:
        enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    with torch.no_grad():
        d = enc(input_ids=torch.tensor([[pad_id]], device=device)).last_hidden_state.shape[-1]
    head = nn.Linear(dim or d, n_outputs).to(device)
    # Causal models pooled at the last token: right padding comes after the pooled token, so the attention mask can be
    # dropped (less memory, faster attention kernels). Checked on a padded example rather than assumed.
    use_mask = pooling != "last" or not _right_padding_harmless(enc, tok, device)
    Y = _targets(y, kind)
    params = list(enc.parameters()) + list(head.parameters())
    if optimizer == "adamw8bit":
        import bitsandbytes as bnb

        opt = bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98),
                                fused=device.type == "cuda")
    n = len(Y)
    order = np.concatenate([rng.permutation(n) for _ in range(max(1, math.ceil(epochs)))])[: max(1, int(epochs * n))]
    steps = math.ceil(len(order) / batch_size)
    if steps < min_steps:
        order = np.concatenate([order] + [rng.permutation(n) for _ in range(math.ceil(min_steps * batch_size / n))])
        steps = max(min_steps, 1)
        order = order[: steps * batch_size]
    warm = max(1, int(warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    bags = NgramBags(counts, flat, off, bag_size, pad_id, seed=seed, dedup=dedup) if mode == "ngram_bags" else None
    if mode == "documents" and tok.padding_side == "left":  # _pool assumes right padding
        raise ValueError("set tokenizer.padding_side = 'right'")
    attn0 = getattr(enc.config, "_attn_implementation", None)
    if attn_implementation == "auto":
        attn_implementation = "eager" if mode == "ngram_bags" else None
    if attn_implementation and attn_implementation != attn0:
        _set_attn(enc, attn_implementation)
    fwd = torch.compile(enc, dynamic=True) if compile else enc
    pin = device.type == "cuda"

    def cpu_batch(b):
        """Everything a micro-batch needs from the CPU (sampled n-grams or tokenized documents), pinned for async copy."""
        if bags is not None:
            out = bags.batch(b)
            groups, inv, n_u = out if dedup else (out, None, len(b) * bag_size)
            groups = [tuple(x.pin_memory() if pin else x for x in g) for g in groups]
            return groups, inv, n_u
        bt = tok([prefix + texts[i] + suffix for i in b], add_special_tokens=True, truncation=True,
                 max_length=max_length, padding=True, return_tensors="pt")
        return tuple(x.pin_memory() if pin else x for x in (bt["input_ids"], bt["attention_mask"]))

    def embed_batch(b, got):
        if bags is not None:
            groups, inv, n_u = got
            out = None
            for idx, T, m, L in groups:
                kw = {"attention_mask": m.to(device, non_blocking=True)} if use_mask else {}
                h = fwd(input_ids=T.to(device, non_blocking=True), **kw).last_hidden_state
                e = _pool(h, L.to(device, non_blocking=True), pooling)
                e = e[:, :dim] if dim else e
                if out is None:
                    out = torch.empty((n_u, e.shape[1]), dtype=e.dtype, device=device)
                out[idx.to(device, non_blocking=True)] = e
            if inv is not None:  # back to one row per sampled n-gram (indexing sums the gradients of repeats)
                out = out[inv.to(device, non_blocking=True)]
            return out.view(len(b), bag_size, -1).mean(1)
        ids, m = (x.to(device, non_blocking=True) for x in got)
        h = fwd(input_ids=ids, attention_mask=m).last_hidden_state
        e = _pool(h, m.sum(1), pooling)
        return e[:, :dim] if dim else e

    # micro-batches in order; the next ones are prepared on a background thread while the GPU trains
    micro = []
    for s_ in range(steps):
        b_all = order[s_ * batch_size: (s_ + 1) * batch_size]
        micro.append([(s_, b, len(b) / len(b_all)) for b in np.array_split(b_all, min(grad_accum, len(b_all)))])
    flat_mb = [x for m in micro for x in m]
    ex = ThreadPoolExecutor(1)
    ahead = 4
    futs = {i: ex.submit(cpu_batch, flat_mb[i][1]) for i in range(min(ahead, len(flat_mb)))}

    t0 = time.time()
    losses = []
    loss_acc = torch.zeros((), device=device)
    it = tqdm(range(steps), desc=f"fine-tuning ({mode})", disable=not verbose)
    k = 0
    for s in it:
        opt.zero_grad(set_to_none=True)
        for _, b, w in micro[s]:
            got = futs.pop(k).result()
            if k + ahead < len(flat_mb):
                futs[k + ahead] = ex.submit(cpu_batch, flat_mb[k + ahead][1])
            k += 1
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = head(embed_batch(b, got).float())
            yb = Y[torch.from_numpy(b)].to(device, non_blocking=True)
            if kind == "multiclass":
                loss = F.cross_entropy(logits, yb)
            elif kind == "regression":
                loss = F.mse_loss(logits, yb)
            else:
                loss = F.binary_cross_entropy_with_logits(logits, yb)
            (loss * w).backward()
            loss_acc += loss.detach() * w
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if (s + 1) % 50 == 0 or s == steps - 1:  # read the loss from the GPU only now and then (each read syncs)
            losses.append(loss_acc.item() / ((s % 50) + 1))
            loss_acc.zero_()
            it.set_postfix(loss=losses[-1])
    ex.shutdown()
    if attn_implementation and attn_implementation != attn0:
        _set_attn(enc, attn0)
    if grad_checkpointing:
        enc.gradient_checkpointing_disable()
    enc.eval()
    finetune_encoder.last_info = {"steps": steps, "seconds": time.time() - t0, "final_loss": losses[-1] if losses else float("nan")}
    return enc
