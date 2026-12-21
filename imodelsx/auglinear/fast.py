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
    if len(keep) == 0:
        import warnings
        warnings.warn(f"no n-gram occurs in {min_frequency} or more documents; keeping all n-grams")
        return grams, C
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


def _default_device(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pool_counts(counts, E, mean: bool = True, block: int = 262144, device=None):
    """Document features counts @ E ([n_docs, d] float32), divided by each document's number of n-gram occurrences
    if mean. E may be float16; it is converted block by block (never all at once). On a GPU (device, default: CUDA if
    available) the sparse products run there block by block; on any GPU error it falls back to scipy on CPU."""
    C = counts.tocsc()
    dev = _default_device(device)
    out = None
    if dev.type == "cuda" and C.shape[0] and C.shape[1]:
        try:
            acc = torch.zeros((C.shape[0], E.shape[1]), dtype=torch.float32, device=dev)
            for a in range(0, C.shape[1], block):
                c = C[:, a: a + block].tocsr()
                if not c.nnz:
                    continue
                ct = torch.sparse_csr_tensor(torch.from_numpy(c.indptr.astype(np.int64)), torch.from_numpy(c.indices.astype(np.int64)),
                                             torch.from_numpy(c.data.astype(np.float32)), size=c.shape).to(dev)
                acc += ct @ torch.from_numpy(np.ascontiguousarray(E[a: a + block])).to(dev).float()
            out = acc.cpu().numpy()
            del acc
        except Exception:  # noqa: BLE001 (no GPU memory, sparse kernels missing on old torch, ...)
            out = None
    if out is None:
        out = np.zeros((C.shape[0], E.shape[1]), np.float32)
        for a in range(0, C.shape[0] and C.shape[1], block):
            c = C[:, a: a + block]
            if c.nnz:
                out += np.asarray(c @ np.asarray(E[a: a + block], np.float32), np.float32)
    if mean:
        out /= np.maximum(np.asarray(counts.sum(1)).ravel(), 1)[:, None].astype(np.float32)
    return out


def fold_blocks(E, mu, sd, W, b, block: int = 262144, device=None):
    """imodelsx.auglinear.fastdict.fold for a large (e.g. float16) E, block by block: per-n-gram scores [V, C] and the
    constant [C]. Runs through torch (GPU if available, else all CPU threads); falls back to CPU on a GPU error."""
    Ws = (W / sd[None, :]).T.astype(np.float32)
    coef = np.empty((E.shape[0], Ws.shape[1]), np.float32)
    dev = _default_device(device)
    for d in ([dev, torch.device("cpu")] if dev.type != "cpu" else [dev]):
        try:
            Wt = torch.from_numpy(Ws).to(d)
            for a in range(0, E.shape[0], block):
                e = torch.from_numpy(np.ascontiguousarray(E[a: a + block])).to(d)
                coef[a: a + block] = (e.float() @ Wt).cpu().numpy()
            break
        except Exception:  # noqa: BLE001
            if d.type == "cpu":
                raise
    return coef, (b - (mu / sd) @ W.T).astype(np.float32)


# ---- the LM ----------------------------------------------------------------------------------------------------------
def load_encoder(checkpoint: str, device="cuda", dtype=torch.bfloat16):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    enc = AutoModel.from_pretrained(checkpoint, trust_remote_code=True, torch_dtype=dtype).to(device).eval()
    return tok, enc


def _backend(tok):
    """The Rust tokenizer behind a fast transformers tokenizer, if it has no truncation or padding set (then encoding
    without special tokens gives the same ids as tok(...) without the Python overhead of transformers' call)."""
    bt = getattr(tok, "backend_tokenizer", None) if getattr(tok, "is_fast", False) else None
    try:
        return bt if bt is not None and bt.truncation is None and bt.padding is None else None
    except Exception:  # noqa: BLE001
        return None


def _tokenize_direct(tok, strings, prefix="", suffix="", max_length=64, special=True, chunk=100_000):
    bt = None if special else _backend(tok)
    if bt is not None:
        encode = getattr(bt, "encode_batch_fast", None) or bt.encode_batch  # no offsets (tokenizers >= 0.20)

        def run(i):
            part = [prefix + s + suffix for s in strings[i: i + chunk]]
            return [e.ids for e in encode(part, add_special_tokens=False)]
    else:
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
    _tokenize_composed.last_prefix = (i1, (len(head) + a_len).astype(np.int64))  # first-word group, prefix length
    return flat, off


def tokenize_strings(tok, strings, prefix: str = "", suffix: str = "", max_length: int = 64, chunk: int = 100_000,
                     check: int = 20_000, seed: int = 0, return_prefix: bool = False):
    """Token ids of each string as one flat int32 array plus offsets (string j = flat[off[j]:off[j + 1]]).

    For word n-grams (no prefix or suffix, at most one space each) and a tokenizer that splits words before
    sub-word merges (BPE and WordPiece models do), the n-grams are tokenized from their words (_tokenize_composed:
    one tokenizer call per distinct word instead of per n-gram). This is checked against tokenizing directly on
    `check` random strings and used only if they all agree; otherwise every string is tokenized directly.
    return_prefix=True also returns (first-word group per string, number of leading tokens it shares with the other
    strings of its group) when the n-grams were composed, else None; embed_ngrams uses it to compute each shared
    prefix once."""
    flat, off, pre = _tokenize_strings(tok, strings, prefix, suffix, max_length, chunk, check, seed)
    return (flat, off, pre) if return_prefix else (flat, off)


def _tokenize_strings(tok, strings, prefix, suffix, max_length, chunk, check, seed):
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
            flat, off = _tokenize_composed(tok, strings, max_length)
            return flat, off, _tokenize_composed.last_prefix
    return (*_tokenize_direct(tok, strings, prefix, suffix, max_length, chunk=chunk), None)


def _pool(h, lens, pooling):
    """Pool right-padded hidden states [b, L, d]: 'last' real token, 'cls' (first) or 'mean' over real tokens."""
    if pooling == "last":
        return h[torch.arange(h.shape[0], device=h.device), lens - 1]
    if pooling == "cls":
        return h[:, 0]
    mask = (torch.arange(h.shape[1], device=h.device)[None, :] < lens[:, None]).unsqueeze(-1).to(h.dtype)
    return (h * mask).sum(1) / mask.sum(1)


@torch.inference_mode()
def _embed_shard(enc, flat, off, idx, pooling, dim, device, token_budget, fwd=None):
    fwd = fwd or enc
    lens = (off[idx + 1] - off[idx]).astype(np.int64)
    out = None
    pending = None  # (positions, pinned host tensor, event): copied back while the GPU runs the next batch
    pin = torch.device(device).type == "cuda"

    def flush():
        p_, h_, ev = pending
        ev.synchronize()
        out[p_] = h_.numpy()

    for L in np.unique(lens):
        sel = idx[lens == L]
        T = flat[(off[sel][:, None] + np.arange(L)[None, :])].astype(np.int64)
        rows = max(1, token_budget // int(L))
        for r in range(0, len(sel), rows):
            b = torch.from_numpy(T[r: r + rows])
            b = (b.pin_memory() if pin else b).to(device, non_blocking=True)
            h = fwd(input_ids=b).last_hidden_state  # equal lengths: no padding, no mask
            e = _pool(h, torch.full((len(b),), int(L), device=device), pooling)
            e = (e[:, :dim] if dim else e).to(torch.float16)
            if out is None:
                out = np.empty((len(idx), e.shape[1]), np.float16)
            pos = np.searchsorted(idx, sel[r: r + rows])
            if not pin:
                out[pos] = e.numpy()
                continue
            host = torch.empty(e.shape, dtype=e.dtype, pin_memory=True)
            host.copy_(e, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            if pending is not None:
                flush()
            pending = (pos, host, ev)
    if pending is not None:
        flush()
    return out


# ---- shared prefixes: 'a', 'a b1', 'a b2', ... start with the same tokens; a causal encoder computes them once ----
def _tree_layout_py():
    import numba as nb

    @nb.njit(cache=True)
    def layout(order, group, plen, glen, W):
        n = len(order)
        brow = np.empty(n, np.int64)
        bcol = np.empty(n, np.int64)
        tree = np.empty(n, np.int64)
        prow = np.empty(n, np.int64)
        pcol = np.empty(n, np.int64)
        psrc = np.empty(n, np.int64)
        k = 0
        r = 0
        c = 0
        cur = -1
        for t in range(n):
            j = order[t]
            p = plen[j]
            b = glen[j] - p
            if group[j] != cur or c + b > W:  # a new prefix instance (new group, or the group's row is full)
                if c + p + b > W:
                    r += 1
                    c = 0
                prow[k] = r
                pcol[k] = c
                psrc[k] = j
                k += 1
                c += p
                cur = group[j]
            brow[t] = r
            bcol[t] = c
            tree[t] = k - 1
            c += b
        return brow, bcol, tree, prow[:k], pcol[:k], psrc[:k], r + 1

    return layout


_TREE_LAYOUT = None


def _tree_rows(off, group, plen, W, idx=None):
    """Rows of width W holding prefix trees: per group, its prefix tokens once (again in each row it continues on),
    then each member's remaining tokens (a branch). Strings with nothing after the prefix keep their last token as
    a branch of a group of their own."""
    global _TREE_LAYOUT
    if _TREE_LAYOUT is None:
        _TREE_LAYOUT = _tree_layout_py()
    glen = (off[1:] - off[:-1]).astype(np.int64)
    plen = np.asarray(plen, np.int64).copy()
    group = np.asarray(group, np.int64).copy()
    lone = plen >= glen
    plen[lone] = glen[lone] - 1
    group[lone] = group.max(initial=0) + 1 + np.flatnonzero(lone)
    idx = np.arange(len(glen)) if idx is None else np.asarray(idx, np.int64)  # strings to lay out (each at most W tokens)
    order = idx[np.argsort(group[idx], kind="stable")]
    brow, bcol, tree, prow, pcol, psrc, R = _TREE_LAYOUT(order, group, plen, glen, W)
    return dict(order=order, plen=plen, glen=glen, brow=brow, bcol=bcol, tree=tree, prow=prow, pcol=pcol, psrc=psrc, R=R, W=W)


def _tree_batch(L, flat, off, r0, r1, pad_id):
    """Token ids, positions, prefix-instance and branch ids [r1 - r0, W] of rows r0..r1, and per string (in L['order']
    order, restricted to these rows) the flat cell indices to pool."""
    W = L["W"]
    R = r1 - r0
    T = np.full(R * W, pad_id, np.int64)
    pos = np.zeros(R * W, np.int64)
    tree = -1 - np.arange(R * W, dtype=np.int64)  # padding: a tree of its own (sees only itself)
    br = np.full(R * W, -2, np.int64)
    pk = np.flatnonzero((L["prow"] >= r0) & (L["prow"] < r1))
    p = L["plen"][L["psrc"][pk]]
    w = np.arange(p.sum()) - np.repeat(np.cumsum(p) - p, p)
    cell = np.repeat((L["prow"][pk] - r0) * W + L["pcol"][pk], p) + w
    T[cell] = flat[np.repeat(off[L["psrc"][pk]], p) + w]
    pos[cell] = w
    tree[cell] = np.repeat(pk, p)
    br[cell] = -1
    bt = np.flatnonzero((L["brow"] >= r0) & (L["brow"] < r1))
    j = L["order"][bt]
    pj, b = L["plen"][j], L["glen"][j] - L["plen"][j]
    w = np.arange(b.sum()) - np.repeat(np.cumsum(b) - b, b)
    start = (L["brow"][bt] - r0) * W + L["bcol"][bt]
    cell = np.repeat(start, b) + w
    T[cell] = flat[np.repeat(off[j] + pj, b) + w]
    pos[cell] = np.repeat(pj, b) + w
    tree[cell] = np.repeat(L["tree"][bt], b)
    br[cell] = np.repeat(j, b)
    first = (L["prow"][L["tree"][bt]] - r0) * W + L["pcol"][L["tree"][bt]]
    return (T.reshape(R, W), pos.reshape(R, W), tree.reshape(R, W), br.reshape(R, W)), j, start + b - 1, first


def _tree_mask(tree, br, form):
    W = tree.shape[1]
    m = (tree[:, :, None] == tree[:, None, :]) & ((br[:, None, :] == -1) | (br[:, :, None] == br[:, None, :]))
    m = (m & torch.ones(W, W, dtype=torch.bool, device=tree.device).tril())[:, None]
    if form == "4d_add":
        m = torch.zeros(m.shape, dtype=torch.float32, device=m.device).masked_fill(~m, torch.finfo(torch.float32).min)
    return m


def _tree_pool(h, last, first, tree, br, glen_j, j, pooling):
    hf = h.reshape(-1, h.shape[-1])
    if pooling == "last":
        return hf[last]
    if pooling == "cls":
        return hf[first]
    # mean over the prefix (shared) + the branch: sums per prefix instance and per branch
    tf, bf = tree.reshape(-1), br.reshape(-1)
    pre = bf == -1
    tid = tf[last]  # prefix instance of each string = tree id at its last cell (its prefix may be empty)
    ut = torch.unique(torch.cat([tf[pre], tid]))
    psum = torch.zeros((len(ut), hf.shape[1]), dtype=torch.float32, device=hf.device).index_add_(
        0, torch.searchsorted(ut, tf[pre]), hf[pre].float())
    isb = bf >= 0
    ub, binv = torch.unique(bf[isb], return_inverse=True)
    bsum = torch.zeros((len(ub), hf.shape[1]), dtype=torch.float32, device=hf.device).index_add_(0, binv, hf[isb].float())
    out = psum[torch.searchsorted(ut, tid)] + bsum[torch.searchsorted(ub, j)]
    return (out / glen_j[:, None]).to(hf.dtype)


@torch.no_grad()
def _tree_mode(enc, tok, device, pooling, W=64):
    """Mask format ('4d_bool' or '4d_add') for which shared-prefix rows give the same pooled embeddings as embedding
    the strings one by one with this (causal) encoder; None if neither does (e.g. a bidirectional encoder)."""
    grams = ["the", "the cat", "the dog", "new", "new york", "new year", "of the", "a", "running fast", "York city"]
    try:
        flat, off = _tokenize_composed(tok, grams, 64)
        group, plen = _tokenize_composed.last_prefix
        was = enc.training
        enc.eval()
        try:
            ref = torch.cat([_pool(enc(input_ids=torch.from_numpy(flat[off[k]:off[k + 1]].astype(np.int64))[None].to(device)).last_hidden_state,
                                   torch.tensor([off[k + 1] - off[k]], device=device), pooling) for k in range(len(grams))]).float()
            L = _tree_rows(off, group, plen, W)
            (T, pos, tree, br), j, last, first = _tree_batch(L, flat, off, 0, L["R"], tok.pad_token_id or 0)
            tt = [torch.from_numpy(x).to(device) for x in (T, pos, tree, br)]
            for form in ("4d_bool", "4d_add"):
                try:
                    h = enc(input_ids=tt[0], attention_mask=_tree_mask(tt[2], tt[3], form), position_ids=tt[1]).last_hidden_state
                except Exception:  # noqa: BLE001
                    continue
                e = torch.empty_like(ref)
                gl = torch.from_numpy(L["glen"][j]).to(device)
                e[torch.from_numpy(j).to(device)] = _tree_pool(h, torch.from_numpy(last).to(device), torch.from_numpy(first).to(device),
                                                               tt[2], tt[3], gl, torch.from_numpy(j).to(device), pooling).float()
                if float(F.cosine_similarity(e, ref, dim=-1).min()) >= 0.999:
                    return form
            return None
        finally:
            enc.train(was)
    except Exception:  # noqa: BLE001
        return None


@torch.inference_mode()
def _embed_tree_shard(enc, fwd, flat, off, L, r0, r1, pooling, dim, device, token_budget, form, pad_id, out):
    rows = max(1, token_budget // L["W"])
    pin = torch.device(device).type == "cuda"
    pending = None
    for a in range(r0, r1, rows):
        (T, pos, tree, br), j, last, first = _tree_batch(L, flat, off, a, min(a + rows, r1), pad_id)
        tt = [torch.from_numpy(x) for x in (T, pos, tree, br, j, last, first, L["glen"][j])]
        tt = [(x.pin_memory() if pin else x).to(device, non_blocking=True) for x in tt]
        h = fwd(input_ids=tt[0], attention_mask=_tree_mask(tt[2], tt[3], form), position_ids=tt[1]).last_hidden_state
        e = _tree_pool(h, tt[5], tt[6], tt[2], tt[3], tt[7], tt[4], pooling)
        e = (e[:, :dim] if dim else e).to(torch.float16)
        if out[0] is None:
            out[0] = np.empty((len(off) - 1, e.shape[1]), np.float16)
        if not pin:
            out[0][j] = e.numpy()
            continue
        host = torch.empty(e.shape, dtype=e.dtype, pin_memory=True)
        host.copy_(e, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        if pending is not None:
            pending[2].synchronize()
            out[0][pending[0]] = pending[1].numpy()
        pending = (j, host, ev)
    if pending is not None:
        pending[2].synchronize()
        out[0][pending[0]] = pending[1].numpy()


def embed_ngrams(enc, flat, off, pooling: str = "mean", dim=None, devices=None, token_budget: int = 131072,
                 compile="auto", attn_implementation: str = "auto", tok=None, prefix=None, tree_width: int = 64,
                 verbose: bool = True):
    """Embeddings [n_strings, d] (float16) of pre-tokenized strings. devices: list of torch devices; the encoder is
    copied to each and the strings are split over them. Strings are batched by token length (no padding, no mask)
    and results are copied back while the GPU runs the next batch. attn_implementation='auto' uses eager attention
    for these short sequences (or give 'sdpa', ..., or None to keep the encoder's); compile='auto' runs the encoder
    through torch.compile on a single CUDA device when there are over 5M tokens (eager + compile was 1.6-2.1x
    faster than SDPA in our tests; compiling takes about a minute). The encoder's own attention is restored after.
    With tok and prefix (tokenize_strings(..., return_prefix=True)), strings that start with the same tokens ('a',
    'a b1', 'a b2', ...) share one copy of them in rows of tree_width tokens, each continuation attending to the shared
    prefix and itself (35-40% fewer tokens on word bigrams); used only if this gives the same embeddings as one by one
    for the encoder (causal models), checked at start."""
    import copy

    n = len(off) - 1
    devices = devices or [next(enc.parameters()).device]
    shards = np.array_split(np.arange(n), len(devices))
    encs = [enc if torch.device(d) == next(enc.parameters()).device else copy.deepcopy(enc).to(d) for d in devices]
    t0 = time.time()
    if attn_implementation == "auto":
        attn_implementation = "eager"
    if compile == "auto":
        compile = len(devices) == 1 and torch.device(devices[0]).type == "cuda" and int(off[-1]) > 5_000_000
    attn0 = [getattr(getattr(e, "config", None), "_attn_implementation", None) for e in encs]
    switched = [_set_attn(e, attn_implementation) for e in encs]
    fwds = [_Compiled(e, bool(compile)) for e in encs]
    form = _tree_mode(encs[0], tok, devices[0], pooling, tree_width) if (tok is not None and prefix is not None and n) else None
    try:
        if form is not None:
            fits = (off[1:] - off[:-1]) <= tree_width
            L = _tree_rows(off, prefix[0], prefix[1], tree_width, np.flatnonzero(fits))
            bounds = np.linspace(0, L["R"], len(devices) + 1).astype(np.int64)
            holder = [None]
            d_out = dim or getattr(getattr(enc, "config", None), "hidden_size", None)
            if d_out:
                holder[0] = np.empty((n, d_out), np.float16)
            pad = tok.pad_token_id if tok.pad_token_id is not None else 0
            with ThreadPoolExecutor(len(devices)) as ex:
                list(ex.map(lambda k: _embed_tree_shard(encs[k], fwds[k], flat, off, L, bounds[k], bounds[k + 1], pooling,
                                                        dim, devices[k], token_budget, form, pad, holder), range(len(devices))))
            long_ = np.flatnonzero(~fits)  # longer than a row: one by one
            if len(long_):
                e = _embed_shard(encs[0], flat, off, long_, pooling, dim, devices[0], token_budget, fwds[0])
                if holder[0] is None:
                    holder[0] = np.empty((n, e.shape[1]), np.float16)
                holder[0][long_] = e
            res = holder[0] if holder[0] is not None else np.zeros((0, 0), np.float16)
            ntok = L["R"] * tree_width + int((off[long_ + 1] - off[long_]).sum())
        else:
            with ThreadPoolExecutor(len(devices)) as ex:
                outs = list(ex.map(lambda k: _embed_shard(encs[k], flat, off, shards[k], pooling, dim, devices[k],
                                                          token_budget, fwds[k]), range(len(devices))))
            outs = [o for o in outs if o is not None]
            res = np.concatenate(outs) if outs else np.zeros((0, 0), np.float16)
            ntok = int(off[-1])
    finally:
        for e, a0, sw in zip(encs, attn0, switched):
            if sw:
                _set_attn(e, a0)
    if verbose:
        how = f"shared prefixes: {ntok:,} row cells" if form else "one by one"
        print(f"\tembedded {n:,} n-grams ({int(off[-1]):,} tokens; {how}) on {len(devices)} device(s) in {time.time() - t0:.0f}s")
    return res


# ---- fine-tuning ----------------------------------------------------------------------------------------------------
def default_ngram_max_tokens(off, max_length: int = 256) -> int:
    """Tokens kept per n-gram when fine-tuning on n-gram bags: the longest tokenized n-gram (offsets off), at least 16
    and at most max_length."""
    longest = int(np.max(np.diff(off))) if len(off) > 1 else 1
    return int(min(max_length, max(16, longest)))


class NgramBags:
    """Samples k n-grams per document (with replacement, probability proportional to count), so the mean of their
    embeddings is an unbiased estimate of the document's mean-pooled Aug-Linear feature."""

    def __init__(self, counts, flat, off, k: int, pad_id: int, max_tok: int = 16, seed: int = 0, dedup: bool = False,
                 buckets=(4, 8), pack: bool = False):
        self.dedup, self.pack = dedup, pack
        self.edges = [0] + [w for w in buckets if w < max_tok] + [max_tok]  # padded widths of the length groups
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
        if self.pack:
            out = self._packed(o0, o1, L, long_)
            return (out, torch.from_numpy(inv.astype(np.int64)), len(cols)) if self.dedup else out
        groups = []
        for lo, W in zip(self.edges[:-1], self.edges[1:]):  # width buckets: little padding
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


def _pack_rows(L, W):
    """Next-fit packing of sequences (longest first) into rows of width W: (row, column of first token) per sequence."""
    order = np.argsort(-L, kind="stable")
    row = np.empty(len(L), np.int64)
    col = np.empty(len(L), np.int64)
    r = c = 0
    for k in order.tolist():
        l_ = int(L[k])
        if c + l_ > W:
            r, c = r + 1, 0
        row[k], col[k] = r, c
        c += l_
    return row, col, (r + 1 if len(L) else 0)


def _packed(self, o0, o1, L, long_):
    """All sequences of a batch packed into rows of width max_tok: token ids, positions restarting at each sequence,
    segment ids (padding gets its own segment per cell), and the flat index of each sequence's first and last token."""
    W = self.max_tok
    row, col, R = _pack_rows(L, W)
    within = np.arange(int(L.sum())) - np.repeat(np.cumsum(L) - L, L)
    tgt = np.repeat(row * W + col, L) + within
    src = np.repeat(o0, L) + within
    is_last = within == np.repeat(L - 1, L)
    src = np.where(is_last & np.repeat(long_, L), np.repeat(o1 - 1, L), src)
    T = np.full(R * W, self.pad_id, np.int64)
    T[tgt] = self.flat[src]
    pos = np.zeros(R * W, np.int64)
    pos[tgt] = within
    seg = -1 - np.arange(R * W, dtype=np.int64)
    seg[tgt] = np.repeat(np.arange(len(L)), L)
    first = row * W + col
    return {"T": torch.from_numpy(T.reshape(R, W)), "pos": torch.from_numpy(pos.reshape(R, W)),
            "seg": torch.from_numpy(seg.reshape(R, W)), "first": torch.from_numpy(first),
            "last": torch.from_numpy(first + L - 1), "L": torch.from_numpy(L.astype(np.int64))}


NgramBags._packed = _packed


def _block_mask(seg, causal: bool, float_dtype=None):
    """[R, 1, W, W] attention mask: a token sees the tokens of its own sequence (earlier ones only if causal)."""
    m = seg[:, :, None] == seg[:, None, :]
    if causal:
        m = m & torch.ones(seg.shape[1], seg.shape[1], dtype=torch.bool, device=seg.device).tril()
    m = m[:, None]
    if float_dtype is not None:  # additive mask for attention code that adds it to the scores (eager)
        m = torch.zeros(m.shape, dtype=float_dtype, device=m.device).masked_fill(~m, torch.finfo(float_dtype).min)
    return m


def _pool_packed(h, pk, pooling):
    hf = h.reshape(-1, h.shape[-1])
    if pooling == "last":
        return hf[pk["last"]]
    if pooling == "cls":
        return hf[pk["first"]]
    seg = pk["seg"].reshape(-1)
    keep = seg >= 0
    out = torch.zeros((len(pk["L"]), hf.shape[1]), dtype=torch.float32, device=hf.device)
    out.index_add_(0, seg[keep], hf[keep].float())
    return (out / pk["L"][:, None]).to(hf.dtype)


_PACK_FORMS = [(c, f) for c in (True, False) for f in ("4d_bool", "4d_add", "3d")]


def _packed_forward(fwd, enc, pk, how, device):
    """Forward pass over packed rows; how = (causal, mask format), the format being whatever this model accepts."""
    causal, form = how
    T = pk["T"].to(device, non_blocking=True)
    m = _block_mask(pk["seg"].to(device, non_blocking=True), causal, torch.float32 if form == "4d_add" else None)
    if form == "3d":
        m = m[:, 0].long()
    return fwd(input_ids=T, attention_mask=m, position_ids=pk["pos"].to(device, non_blocking=True)).last_hidden_state


@torch.no_grad()
def _packing_mode(enc, tok, device, pooling, max_tok=16):
    """(causal, mask format) for which packing several n-grams into one row (block mask, positions restarting at each
    n-gram) gives the same pooled embeddings as embedding them one by one with this encoder; None if none does."""
    words = ["the cat", "of the", "a", "new york city", "is", "running fast", "42", "Hello, world"]
    seqs = [tok(w, add_special_tokens=True)["input_ids"][:max_tok] for w in words]
    seqs = [s_ for s_ in seqs if len(s_) <= max_tok // 2] or seqs[:1]
    L = np.array([len(s_) for s_ in seqs])
    flat = np.concatenate(seqs).astype(np.int64)
    off = np.concatenate([[0], np.cumsum(L)])
    was = enc.training
    enc.eval()
    try:
        return _packing_mode_check(enc, tok, device, pooling, max_tok, seqs, L, flat, off)
    except Exception:  # noqa: BLE001 (anything unexpected: no packing, as before)
        return None
    finally:
        enc.train(was)


def _packing_mode_check(enc, tok, device, pooling, max_tok, seqs, L, flat, off):
    ref = torch.cat([_pool(enc(input_ids=torch.tensor([s_], device=device)).last_hidden_state,
                           torch.tensor([len(s_)], device=device), pooling) for s_ in seqs]).float()
    bags = NgramBags.__new__(NgramBags)
    bags.flat, bags.max_tok, bags.pad_id = flat, max_tok, tok.pad_token_id if tok.pad_token_id is not None else 0
    pk = bags._packed(off[:-1], off[1:], L, np.zeros(len(L), bool))
    for how in _PACK_FORMS:
        try:
            e = _pool_packed(_packed_forward(enc, enc, pk, how, device), {k: v.to(device) for k, v in pk.items()},
                             pooling).float()
        except Exception:
            continue
        if float((e - ref).abs().max()) <= 1e-2 * float(ref.abs().max()) + 1e-4:
            return how
    return None


def _targets(y, kind):
    if kind == "multiclass":
        return torch.as_tensor(np.asarray(y), dtype=torch.long)
    y = torch.as_tensor(np.asarray(y, np.float32))
    return y[:, None] if y.ndim == 1 else y


def _set_attn(enc, impl) -> bool:
    """Switch the attention implementation of a loaded model, where this transformers version allows it (newer ones
    pick the attention function at run time; older ones fix it when the model is built, and are left unchanged)."""
    if impl is None or getattr(getattr(enc, "config", None), "_attn_implementation", None) in (None, impl):
        return False
    try:
        if hasattr(enc, "set_attn_implementation"):
            enc.set_attn_implementation(impl)
            return True
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: F401 (run-time dispatch exists)

        enc.config._attn_implementation = impl
        return True
    except Exception:
        return False


class _Compiled:
    """enc run through torch.compile when asked for and available; if compiling fails (old torch, no Triton, an
    unsupported model), warns once and runs the plain module instead."""

    def __init__(self, mod, enabled: bool):
        self.mod, self.fn = mod, None
        if enabled and hasattr(torch, "compile"):
            try:
                self.fn = torch.compile(mod, dynamic=True)
            except Exception as e:  # noqa: BLE001
                _warn_no_compile(e)

    def __call__(self, *args, **kwargs):
        if self.fn is not None:
            try:
                return self.fn(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                if "out of memory" in str(e).lower():
                    raise
                _warn_no_compile(e)
                self.fn = None
        return self.mod(*args, **kwargs)


def _warn_no_compile(e):
    import warnings

    warnings.warn(f"torch.compile unavailable here ({type(e).__name__}: {str(e)[:200]}); running without it")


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
                     compile: bool = False, dedup: bool = True, pack: bool = True, attn_implementation: str = "auto",
                     lora_rank: int = 0, lora_alpha: float = None, lora_plus_ratio: float = 16.0, verbose: bool = True,
                     ngram_max_tokens: int = None):
    """Fine-tune `enc` in place on the training labels with a linear head on top of its pooled output.

    kind: 'regression' (MSE), 'binary' or 'multilabel' (BCE), 'multiclass' (cross-entropy); y: targets (class indices
    for multiclass, 0/1 matrix for multilabel). mode='documents' embeds whole documents (texts, truncated to
    max_length tokens); mode='ngram_bags' embeds bag_size n-grams sampled per document (needs counts, flat, off) and
    averages them, i.e. trains the Aug-Linear model end to end. AdamW (optimizer='adamw8bit' uses bitsandbytes'
    8-bit AdamW, for large models), fp32 weights with bf16 autocast, linear warmup and decay, min_steps optimizer
    steps at least (small datasets get several passes); grad_accum splits each batch into that many micro-batches
    (less GPU memory, same result); compile=True runs the encoder through torch.compile (fused kernels: faster and
    about half the activation memory). The next batches are prepared on a background thread while the GPU trains.

    Speed options for mode='ngram_bags' (all on by default; same loss and gradients up to float rounding):
    dedup=True embeds each distinct sampled n-gram once per batch and reuses it for its repeats (frequent n-grams are
    drawn many times); pack=True puts many n-grams in each row of max 16 tokens with a block-diagonal attention mask
    and positions restarting at each n-gram, so a batch is one forward pass with almost no padding (checked at start
    against embedding n-grams one by one, for this encoder; skipped if they differ); attn_implementation='auto' uses
    'eager' attention for these short rows (fastest in our tests) and keeps the encoder's own for documents (or give
    'sdpa', 'eager', ..., or None to keep the encoder's). lora_rank > 0 trains LoRA adapters (needs peft) on every
    linear layer instead of all weights, with LoRA+ (the B matrices learn lora_plus_ratio times faster than lr), and
    merges them into the weights at the end: less memory and faster for large encoders; use a larger lr (e.g. 1e-4).
    ngram_max_tokens (mode='ngram_bags'): an n-gram longer than this keeps its first ngram_max_tokens - 1 tokens and its
    last one; by default the longest tokenized n-gram (at least 16, at most max_length), so n-grams after a long
    embedding prefix are seen whole (a fixed 16 cut prefixed n-grams down to the prefix alone).
    Returns the encoder (in eval mode)."""
    device = next(enc.parameters()).device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pm = None
    if lora_rank:  # LoRA on every linear layer (peft); LoRA+: the B matrices learn lora_plus_ratio times faster
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as e:
            raise ImportError("lora_rank > 0 needs peft: pip install 'imodelsx[lora]'") from e

        enc.train()
        pm = get_peft_model(enc, LoraConfig(r=lora_rank, lora_alpha=lora_alpha or lora_rank, lora_dropout=0.0,
                                            target_modules="all-linear"))
        for n_, p_ in enc.named_parameters():
            if "lora_" in n_:
                p_.data = p_.data.float()
    else:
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
    params = [p for p in enc.parameters() if p.requires_grad] + list(head.parameters())
    groups = [{"params": params}]
    if lora_rank:
        lb = [p for n_, p in enc.named_parameters() if p.requires_grad and "lora_B" in n_]
        rest = [p for n_, p in enc.named_parameters() if p.requires_grad and "lora_B" not in n_] + list(head.parameters())
        groups = [{"params": rest}, {"params": lb, "lr": lr * lora_plus_ratio}]
    if optimizer == "adamw8bit":
        import bitsandbytes as bnb

        opt = bnb.optim.AdamW8bit(groups, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    else:
        try:
            opt = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98),
                                    fused=device.type == "cuda")
        except (TypeError, RuntimeError):  # torch without fused AdamW (for this device or dtype)
            opt = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    # n-gram bags: documents without any dictionary n-gram have nothing to sample (and zero features), so skip them
    pool = (np.flatnonzero(np.diff(counts.tocsr().indptr) > 0) if mode == "ngram_bags" else np.arange(len(Y)))
    if len(pool) == 0:
        pool = np.arange(len(Y))
    n = len(pool)
    perm = lambda: pool[rng.permutation(n)]
    order = np.concatenate([perm() for _ in range(max(1, math.ceil(epochs)))])[: max(1, int(epochs * n))]
    steps = math.ceil(len(order) / batch_size)
    if steps < min_steps:
        order = np.concatenate([order] + [perm() for _ in range(math.ceil(min_steps * batch_size / n))])
        steps = max(min_steps, 1)
        order = order[: steps * batch_size]
    warm = max(1, int(warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    attn0 = getattr(getattr(enc, "config", None), "_attn_implementation", None)
    if attn_implementation == "auto":
        attn_implementation = "eager" if mode == "ngram_bags" else None
    switched = _set_attn(enc, attn_implementation)
    if mode == "ngram_bags" and ngram_max_tokens is None:
        ngram_max_tokens = default_ngram_max_tokens(off, max_length)
    packing = _packing_mode(enc, tok, device, pooling, ngram_max_tokens) if (pack and mode == "ngram_bags") else None
    if verbose and pack and mode == "ngram_bags":
        print(f"\tpacking n-grams into rows: {packing or 'no (packed embeddings differ for this encoder)'}")
    bags = (NgramBags(counts, flat, off, bag_size, pad_id, max_tok=ngram_max_tokens, seed=seed, dedup=dedup,
                      pack=packing is not None)
            if mode == "ngram_bags" else None)
    if mode == "documents" and tok.padding_side == "left":  # _pool assumes right padding
        raise ValueError("set tokenizer.padding_side = 'right'")
    fwd = _Compiled(enc, compile)
    pin = device.type == "cuda"

    def cpu_batch(b):
        """Everything a micro-batch needs from the CPU (sampled n-grams or tokenized documents), pinned for async copy."""
        if bags is not None:
            out = bags.batch(b)
            groups, inv, n_u = out if dedup else (out, None, len(b) * bag_size)
            if packing:
                groups = {k: (v.pin_memory() if pin else v) for k, v in groups.items()}
            else:
                groups = [tuple(x.pin_memory() if pin else x for x in g) for g in groups]
            return groups, inv, n_u
        bt = tok([prefix + texts[i] + suffix for i in b], add_special_tokens=True, truncation=True,
                 max_length=max_length, padding=True, return_tensors="pt")
        return tuple(x.pin_memory() if pin else x for x in (bt["input_ids"], bt["attention_mask"]))

    def embed_batch(b, got):
        if bags is not None:
            groups, inv, n_u = got
            out = None
            if packing:
                pk = {k: v.to(device, non_blocking=True) for k, v in groups.items()}
                out = _pool_packed(_packed_forward(fwd, enc, pk, packing, device), pk, pooling)
                out = out[:, :dim] if dim else out
                groups = []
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
    if switched:
        _set_attn(enc, attn0)
    if pm is not None:  # fold the adapters into the weights: a plain encoder again
        pm.merge_and_unload()
    if grad_checkpointing:
        enc.gradient_checkpointing_disable()
    enc.eval()
    finetune_encoder.last_info = {"steps": steps, "seconds": time.time() - t0, "final_loss": losses[-1] if losses else float("nan")}
    return enc
