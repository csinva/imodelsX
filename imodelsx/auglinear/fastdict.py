"""Compiled n-gram dictionary for fast Aug-Linear inference (no LM at test time).

A linear model on standardized, mean- (or sum-) pooled n-gram embeddings collapses to one score vector per n-gram:
    score(doc) = const + (1 / n_seen) * sum_{seen n-grams g of doc} c_g      (mean pooling; sum pooling drops 1/n_seen)
with c_g = W (e_g / sd) and const = b - W (mu / sd) (see fold()). n-grams not in the dictionary are dropped.

FastDict scores documents with one compiled pass per document (Numba, parallel over documents, GIL released):
  * tokenization identical to TOKEN_RE (\\w+ runs or single [^\\w\\s] characters), via a per-code-point class table;
  * Python strings are read in place (CPython compact str layout, checked at import; else a UTF-8 path);
  * each token is hashed over its code points (FNV-1a + splitmix64 finalizer) into 64-bit unigram / bigram keys;
  * two open-addressing hash tables (unigrams, bigrams) hold key and scores in the same slot;
  * keys are probed with software prefetch, so the table's cache misses overlap.
Throughput on one Xeon 8468V core is about 200 MiB of text per second (about 1.8 GiB/s on 12 cores).
"""

import ctypes
import os
import sys
from pathlib import Path

import numba as nb
import numpy as np
from llvmlite import ir
from numba.core import cgutils, types
from numba.extending import intrinsic

import regex

TOKEN_PATTERN = r"\w+|[^\w\s]"
TOKEN_RE = regex.compile(TOKEN_PATTERN, regex.UNICODE)


def doc_ngrams(text: str, n: int = 2, all_ngrams: bool = True) -> list:
    """Word n-grams of a document: tokens are \\w+ runs or single [^\\w\\s] characters (case kept), joined by a space.
    all_ngrams=True gives every order 1..n, else only order n. This is the tokenizer FastDict reproduces."""
    toks = TOKEN_RE.findall(text)
    out = list(toks) if (all_ngrams or n == 1) else []
    for k in range(2, n + 1):
        if all_ngrams or k == n:
            out.extend(" ".join(toks[i: i + k]) for i in range(len(toks) - k + 1))
    return out

CACHE = Path(os.environ.get("IMODELSX_CACHE", Path.home() / ".cache" / "imodelsx"))
WORD, SPACE, OTHER = 1, 2, 3
FNV0, FNVP = np.uint64(0xCBF29CE484222325), np.uint64(0x100000001B3)
PF = 32  # prefetch distance in keys (0 = off)


def charclass() -> np.ndarray:
    """uint8[0x110000]: WORD / SPACE / OTHER for every code point, from the tokenizer's own regex (cached)."""
    f = CACHE / "charclass.npy"
    if f.exists():
        return np.load(f)
    w, sp = regex.compile(r"\w"), regex.compile(r"\s")
    cls = np.full(0x110000, OTHER, np.uint8)
    for cp in range(0x110000):
        c = chr(cp)
        if w.fullmatch(c):
            cls[cp] = WORD
        elif sp.fullmatch(c):
            cls[cp] = SPACE
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, cls)
    return cls


# ---- low-level helpers ---------------------------------------------------------------------------------------------
def _loader(nbtype):
    @intrinsic
    def load(typingctx, addr):
        def codegen(context, builder, sig, args):
            lt = context.get_value_type(nbtype)
            return builder.load(builder.inttoptr(args[0], lt.as_pointer()))

        return nbtype(types.int64), codegen

    return load


_ld_u8, _ld_u16, _ld_u32, _ld_i64 = _loader(types.uint8), _loader(types.uint16), _loader(types.uint32), _loader(types.int64)


@intrinsic
def _prefetch(typingctx, addr):
    def codegen(context, builder, sig, args):
        i32 = ir.IntType(32)
        ptr_t = ir.PointerType(ir.IntType(8))
        fn = cgutils.get_or_insert_function(builder.module, ir.FunctionType(ir.VoidType(), [ptr_t, i32, i32, i32]),
                                            "llvm.prefetch.p0")
        builder.call(fn, [builder.inttoptr(args[0], ptr_t), i32(0), i32(3), i32(1)])
        return context.get_dummy_value()

    return types.void(types.int64), codegen


@nb.njit(inline="always")
def _fmix(h):
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return h ^ (h >> np.uint64(31))


@nb.njit(inline="always")
def _key1(h):
    k = _fmix(h ^ np.uint64(0x5BD1E995))
    return k if k != np.uint64(0) else np.uint64(1)


@nb.njit(inline="always")
def _key2(h1, h2):
    k = _fmix(_fmix(h1) ^ (h2 + np.uint64(0x9E3779B97F4A7C15)))
    return k if k != np.uint64(0) else np.uint64(1)


@nb.njit(inline="always")
def _step(h, cp):
    return (h ^ np.uint64(cp)) * FNVP


# ---- table ---------------------------------------------------------------------------------------------------------
@nb.njit
def _gram_keys(cps, starts, ends):
    """Keys of n-gram strings ('tok' or 'tok1 tok2' as code points; tokens never contain spaces)."""
    out = np.empty(len(starts), np.uint64)
    big = np.zeros(len(starts), np.bool_)
    for j in range(len(starts)):
        h1 = FNV0
        h = FNV0
        two = False
        for i in range(starts[j], ends[j]):
            c = cps[i]
            if c == 32:
                h1, h, two = h, FNV0, True
            else:
                h = _step(h, c)
        out[j] = _key2(h1, h) if two else _key1(h)
        big[j] = two
    return out, big


@nb.njit
def _insert(tk, tv, keys, coef, mask):
    C = coef.shape[1]
    for j in range(len(keys)):
        k = keys[j]
        slot = k & mask
        while tk[slot, 0] != np.uint64(0):
            if tk[slot, 0] == k:
                return j  # duplicate key: 64-bit collision between two different n-grams
            slot = (slot + np.uint64(1)) & mask
        tk[slot, 0] = k
        for c in range(C):
            tv[slot, 2 + c] = coef[j, c]
    return -1


def _table(keys, coef, load, grams, idx):
    C = coef.shape[1]
    width = 1 + (C + 1) // 2  # uint64 words per slot: key, then C float32 scores
    cap = 1 << int(np.ceil(np.log2(max(len(keys) / load, 2))))
    table = np.zeros((cap, width), np.uint64)
    dup = _insert(table, table.view(np.float32), keys, coef, np.uint64(cap - 1))
    if dup >= 0:
        raise ValueError(f"64-bit key collision at n-gram {idx[dup]}: {grams[idx[dup]]!r}")
    return table


def gram_keys(grams: list[str]):
    """-> (64-bit keys, is-bigram flags) of the n-gram strings; depends only on the strings, so it can be computed
    once and reused when the same n-grams get new coefficients (build_tables(..., keys=))."""
    cps = np.frombuffer("\n".join(grams).encode("utf-32-le", "surrogatepass"), np.uint32)
    nl = np.flatnonzero(cps == 10)
    starts = np.concatenate([[0], nl + 1]).astype(np.int64)
    ends = np.concatenate([nl, [len(cps)]]).astype(np.int64)
    return _gram_keys(cps, starts, ends)


def build_tables(grams: list[str], coef: np.ndarray, load: float = 0.5, keys=None):
    """Two open-addressing tables (unigrams, bigrams); row = [key (uint64), C float32 scores packed after it];
    capacity = 2^k >= len/load. The unigram table is small (about 1M rows, tens of MB), so it stays in cache."""
    coef = np.ascontiguousarray(coef, np.float32)
    keys, big = gram_keys(grams) if keys is None else keys
    iu, ib = np.flatnonzero(~big), np.flatnonzero(big)
    return _table(keys[iu], coef[iu], load, grams, iu), _table(keys[ib], coef[ib], load, grams, ib)


def fold(E, mu, sd, W, b):
    """Collapse (embeddings E [V, d], standardization mu/sd [d], linear layer W [C, d], b [C]) into per-n-gram
    scores coef [V, C] and the constant [C]: W((mean_g e_g - mu) / sd) + b = mean_g coef_g + const."""
    Ws = (W / sd[None, :]).T.astype(np.float32)  # [d, C]
    return (E.astype(np.float32) @ Ws), (b - (mu / sd) @ W.T).astype(np.float32)


# ---- scoring -------------------------------------------------------------------------------------------------------
@nb.njit(inline="always")
def _probe(keys, k0, nk, tk, tv, C, acc, pf):
    """Sum the scores of keys[k0 : k0 + nk] found in the table; returns the number found."""
    n = 0
    mask = np.uint64(tk.shape[0] - 1)
    tbase = tk.ctypes.data
    row_bytes = np.int64(tk.shape[1] * 8)
    for q in range(k0, min(k0 + pf, k0 + nk)):  # the first pf keys (the loop below prefetches pf ahead)
        _prefetch(tbase + np.int64(keys[q] & mask) * row_bytes)
    for q in range(k0, k0 + nk):
        if pf > 0 and q + pf < k0 + nk:
            _prefetch(tbase + np.int64(keys[q + pf] & mask) * row_bytes)
        k = keys[q]
        slot = k & mask
        while True:
            kk = tk[slot, 0]
            if kk == k:
                for cc in range(C):
                    acc[cc] += tv[slot, 2 + cc]
                n += 1
                break
            if kk == np.uint64(0):
                break
            slot = (slot + np.uint64(1)) & mask
    return n


@nb.njit(inline="always")
def _cp_str(base, kind, i):
    if kind == 1:
        return np.int64(_ld_u8(base + i))
    if kind == 2:
        return np.int64(_ld_u16(base + 2 * i))
    return np.int64(_ld_u32(base + 4 * i))


def _make_tok(ld, width):
    """Tokenize + hash a str's code points (fixed width): unigram keys to keys[0:nt], bigram keys to
    keys[off:off + nt - 1]; returns nt. Branch-free: per code point, the running token hash restarts where a token
    starts and the hash is appended (index advanced) where a token ends, from the classes of this and the next
    code point; keys are then derived from the token hashes. Same keys as a branchy scan, 1.5x faster."""

    @nb.njit(inline="always")
    def tok(base, L, cls, keys, off):
        if L == 0:
            return 0
        th = keys[off:]  # token hashes, later overwritten by the bigram keys
        nt = 0
        h = FNV0
        prevw = False
        cpn = np.int64(ld(base))
        cn = cls[cpn]
        for i in range(L):
            cp, c = cpn, cn
            if i + 1 < L:
                cpn = np.int64(ld(base + width * (i + 1)))
                cn = cls[cpn]
            else:
                cn = np.uint8(SPACE)
            word = c == WORD
            start = (c != SPACE) & ~(word & prevw)
            h = FNV0 if start else h
            h = _step(h, cp)
            th[nt] = h
            nt += np.int64((c != SPACE) & ~(word & (cn == WORD)))
            prevw = word
        return _finish(keys, th, nt)

    return tok


@nb.njit(inline="always")
def _finish(keys, th, nt):
    for t in range(nt):
        keys[t] = _key1(th[t])
    for t in range(nt - 1):
        th[t] = _key2(th[t], th[t + 1])
    return nt


_tok1, _tok2, _tok4 = _make_tok(_ld_u8, 1), _make_tok(_ld_u16, 2), _make_tok(_ld_u32, 4)


@nb.njit(parallel=True, nogil=True)
def _score_str(addrs, cls, tu, tb, C, const, out, nseen, pf, mean):
    """Documents given as addresses of CPython compact str objects (layout verified in _str_layout_ok)."""
    tuv, tbv = tu.view(np.float32), tb.view(np.float32)
    for d in nb.prange(len(addrs)):
        a = addrs[d]
        L = _ld_i64(a + 16)
        st = _ld_u32(a + 32)
        kind = np.int64((st >> np.uint32(2)) & np.uint32(7))
        base = a + (40 if (st >> np.uint32(6)) & np.uint32(1) else 56)
        keys = np.empty(2 * L + 2, np.uint64)  # unigram keys at [0, L], bigram keys from L + 1
        if kind == 1:
            nu = _tok1(base, L, cls, keys, L + 1)
        elif kind == 2:
            nu = _tok2(base, L, cls, keys, L + 1)
        else:
            nu = _tok4(base, L, cls, keys, L + 1)
        acc = np.zeros(C, np.float32)
        n = _probe(keys, 0, nu, tu, tuv, C, acc, pf) + _probe(keys, L + 1, max(nu - 1, 0), tb, tbv, C, acc, pf)
        inv = np.float32(1.0) / np.float32(max(n, 1)) if mean else np.float32(1.0)
        for cc in range(C):
            out[d, cc] = const[cc] + acc[cc] * inv
        nseen[d] = n


@nb.njit(inline="always")
def _cp_utf8(buf, i):
    b0 = buf[i]
    if b0 < 0x80:
        return np.int64(b0), 1
    if b0 < 0xE0:
        return (np.int64(b0 & 0x1F) << 6) | np.int64(buf[i + 1] & 0x3F), 2
    if b0 < 0xF0:
        return (np.int64(b0 & 0x0F) << 12) | (np.int64(buf[i + 1] & 0x3F) << 6) | np.int64(buf[i + 2] & 0x3F), 3
    return ((np.int64(b0 & 0x07) << 18) | (np.int64(buf[i + 1] & 0x3F) << 12) | (np.int64(buf[i + 2] & 0x3F) << 6)
            | np.int64(buf[i + 3] & 0x3F)), 4


@nb.njit(parallel=True, nogil=True)
def _score_utf8(buf, starts, ends, cls, tu, tb, C, const, out, nseen, pf, mean):
    tuv, tbv = tu.view(np.float32), tb.view(np.float32)
    for d in nb.prange(len(starts)):
        i, e = starts[d], ends[d]
        off = e - i + 1
        keys = np.empty(2 * off, np.uint64)
        nk = 0
        if i < e:
            th = keys[off:]
            h = FNV0
            prevw = False
            cpn, ln = _cp_utf8(buf, i)
            cn = cls[cpn]
            while i < e:
                cp, c = cpn, cn
                i += ln
                if i < e:
                    cpn, ln = _cp_utf8(buf, i)
                    cn = cls[cpn]
                else:
                    cn = np.uint8(SPACE)
                word = c == WORD
                start = (c != SPACE) & ~(word & prevw)
                h = FNV0 if start else h
                h = _step(h, cp)
                th[nk] = h
                nk += np.int64((c != SPACE) & ~(word & (cn == WORD)))
                prevw = word
            nk = _finish(keys, th, nk)
        acc = np.zeros(C, np.float32)
        n = _probe(keys, 0, nk, tu, tuv, C, acc, pf) + _probe(keys, off, max(nk - 1, 0), tb, tbv, C, acc, pf)
        inv = np.float32(1.0) / np.float32(max(n, 1)) if mean else np.float32(1.0)
        for cc in range(C):
            out[d, cc] = const[cc] + acc[cc] * inv
        nseen[d] = n


def _str_layout_ok() -> bool:
    """True if this interpreter stores str as CPython 3.12+ compact objects with the offsets _score_str assumes."""
    if sys.implementation.name != "cpython" or sys.version_info < (3, 12) or sys.maxsize != 2**63 - 1:
        return False
    for s in ("ab", "h\xe9llo", "日本", "x\U0001f600", "z\ud800"):
        s = "".join([s, ""])
        raw = ctypes.string_at(id(s), 40)
        L, st = int.from_bytes(raw[16:24], "little"), int.from_bytes(raw[32:36], "little")
        kind, compact, asc = (st >> 2) & 7, (st >> 5) & 1, (st >> 6) & 1
        if L != len(s) or not compact or kind not in (1, 2, 4):
            return False
        data = ctypes.string_at(id(s) + (40 if asc else 56), L * kind)
        if data.decode({1: "latin-1", 2: "utf-16-le", 4: "utf-32-le"}[kind], "surrogatepass") != s:
            return False
    return True


STR_OK = _str_layout_ok()


def to_buffer(texts: list[str]):
    """One UTF-8 buffer + per-document byte ranges (each document encoded on its own)."""
    try:
        parts = [t.encode() for t in texts]
    except UnicodeEncodeError:  # lone surrogates
        parts = [t.encode("utf-8", "surrogatepass") for t in texts]
    ends = np.cumsum(np.fromiter(map(len, parts), np.int64, len(parts)))
    return np.frombuffer(b"".join(parts), np.uint8), np.concatenate([[0], ends[:-1]]).astype(np.int64), ends


class FastDict:
    """Compiled dictionary from n-grams (unigrams 'tok' and bigrams 'tok1 tok2', as doc_ngrams gives) to score vectors.

    score(texts) returns, per document, const + the mean (mean=True) or sum of the score vectors of its n-grams found
    in the dictionary, plus how many were found. Exact against reference() (Python tokenizer + dict)."""

    def __init__(self, grams: list, coef: np.ndarray, const=None, mean: bool = True, load: float = 0.5, pf: int = PF,
                 chunk: int = 16, keys=None):
        coef = np.asarray(coef, np.float32)
        if coef.ndim == 1:
            coef = coef[:, None]
        if keys is None and any(g.count(" ") > 1 for g in grams):
            raise ValueError("FastDict supports unigrams and bigrams only (ngrams <= 2)")
        self.mean = bool(mean)
        self.C = coef.shape[1]
        self.tu, self.tb = build_tables(grams, coef, load, keys)  # keys: optional cached gram_keys(grams)
        self.const = np.zeros(self.C, np.float32) if const is None else np.asarray(const, np.float32)
        self.cls = charclass()
        self.pf = pf
        self.chunk = chunk  # numba parallel chunk size (0 = static split of the documents over threads)

    def score(self, texts: list[str]):
        """-> (scores [n, C] float32, n_seen [n] int64). Reads the str objects in place (no encoding)."""
        if not STR_OK or any(type(t) is not str for t in texts):
            return self.score_bytes(*to_buffer(texts))
        addrs = np.fromiter(map(id, texts), np.int64, len(texts))
        out = np.empty((len(texts), self.C), np.float32)
        nseen = np.empty(len(texts), np.int64)
        prev = nb.set_parallel_chunksize(self.chunk)
        _score_str(addrs, self.cls, self.tu, self.tb, self.C, self.const, out, nseen, self.pf, self.mean)
        nb.set_parallel_chunksize(prev)
        return out, nseen  # `texts` (and so every str) stays referenced by the caller during the call

    def score_bytes(self, buf: np.ndarray, starts: np.ndarray, ends: np.ndarray):
        """Score documents already in UTF-8 (e.g. read from disk): buf uint8, byte ranges [starts, ends)."""
        out = np.empty((len(starts), self.C), np.float32)
        nseen = np.empty(len(starts), np.int64)
        prev = nb.set_parallel_chunksize(self.chunk)
        _score_utf8(buf, starts, ends, self.cls, self.tu, self.tb, self.C, self.const, out, nseen, self.pf, self.mean)
        nb.set_parallel_chunksize(prev)
        return out, nseen


def reference(texts, grams, coef, const, mean: bool = True):
    """Reference: Python tokenizer + dict, plus mean (or sum) over seen n-grams."""
    idx = {g: i for i, g in enumerate(grams)}
    out = np.empty((len(texts), coef.shape[1]), np.float32)
    nseen = np.empty(len(texts), np.int64)
    for d, t in enumerate(texts):
        rows = [j for j in map(idx.get, doc_ngrams(t, 2)) if j is not None]
        nseen[d] = len(rows)
        out[d] = const + (coef[rows].sum(0) / (max(len(rows), 1) if mean else 1) if rows else 0)
    return out, nseen


def _check_fold():
    """fold() reproduces the linear model on standardized mean-pooled features."""
    rng = np.random.default_rng(1)
    V, d, C, D = 50, 16, 3, 20
    E = rng.standard_normal((V, d)).astype(np.float32)
    mu, sd = rng.standard_normal(d), rng.random(d) + 0.5
    W, b = rng.standard_normal((C, d)), rng.standard_normal(C)
    coef, const = fold(E, mu, sd, W, b)
    docs = [rng.integers(0, V, rng.integers(1, 30)) for _ in range(D)]
    direct = np.stack([W @ ((E[g].mean(0) - mu) / sd) + b for g in docs])
    folded = np.stack([coef[g].mean(0) + const for g in docs])
    err = float(np.abs(direct - folded).max())
    print({"fold_max_abs_err": err})
    return err < 1e-4
