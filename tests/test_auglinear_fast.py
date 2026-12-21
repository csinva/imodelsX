import pickle

import numpy as np
import pytest
from transformers import BertConfig, BertModel, BertTokenizer

from imodelsx import AugLinearClassifier, AugLinearRegressor
from imodelsx.auglinear.fastdict import FastDict, doc_ngrams, fold, reference, to_buffer
from imodelsx.auglinear.linear import TorchLinear

TEXTS = [
    "good movie, great film!", "bad film; awful movie.", "good good film", "an awful, bad movie",
    "Ünïcödé wörds and naïve café", "日本語のテキスト and English", "emoji 😀 here", "tabs\tand\nnewlines  x",
    "", "  ", "x", "a_b c-d e.f", "combining é marks", "किताब hindi",
]


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("tiny")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad", "movie", "film", "great", "awful", ",", "!"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizer(vocab_file=str(tmp_path / "vocab.txt"), model_max_length=32).save_pretrained(tmp_path)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=32, max_position_embeddings=64)).save_pretrained(tmp_path)
    return str(tmp_path)


@pytest.mark.parametrize("mean", [True, False])
def test_fastdict_matches_reference(mean):
    rng = np.random.default_rng(0)
    grams = sorted({g for t in TEXTS[::2] for g in doc_ngrams(t, 2)})
    coef = rng.standard_normal((len(grams), 3)).astype(np.float32)
    const = rng.standard_normal(3).astype(np.float32)
    fd = FastDict(grams, coef, const, mean=mean)
    ref, nref = reference(TEXTS, grams, coef, const, mean=mean)
    for out, n in (fd.score(TEXTS), fd.score_bytes(*to_buffer(TEXTS))):
        np.testing.assert_array_equal(n, nref)
        np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_fold():
    rng = np.random.default_rng(1)
    E = rng.standard_normal((50, 8)).astype(np.float32)
    mu, sd = rng.standard_normal(8), rng.random(8) + 0.5
    W, b = rng.standard_normal((3, 8)), rng.standard_normal(3)
    coef, const = fold(E, mu, sd, W, b)
    g = rng.integers(0, 50, 7)
    np.testing.assert_allclose(coef[g].mean(0) + const, W @ ((E[g].mean(0) - mu) / sd) + b, rtol=1e-4, atol=1e-4)


def _check_scores(m, X):
    """Compiled-dictionary scores equal the linear model applied to the standardized features."""
    Z = (m.transform(X) - m.mu_) / m.sd_
    W, b = np.atleast_2d(m.linear.coef_), np.atleast_1d(m.linear.intercept_)
    expected = Z @ W.T + b
    np.testing.assert_allclose(m.decision_function(X).reshape(len(X), -1), expected, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("pooling", ["sum", "mean"])
def test_fast_classifier_binary(tiny_checkpoint, pooling):
    X = TEXTS[:4] * 5
    y = np.tile([1, 0, 1, 0], 5)
    m = AugLinearClassifier(checkpoint=tiny_checkpoint, ngrams=2, all_ngrams=True, fast_inference=True,
                            ngram_pooling=pooling, embedding_prefix="", devices=["cpu"])
    m.fit(X, y, verbose=False)
    _check_scores(m, X)
    p = m.predict_proba(X)
    assert p.shape == (len(X), 2)
    np.testing.assert_array_equal(m.predict(X), m.classes_[p.argmax(1)])
    assert "good" in m.coefs_dict_
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m2.predict_proba(X), p)


def test_fast_multiclass_multilabel_regression(tiny_checkpoint):
    X = TEXTS[:4] * 5
    kw = dict(checkpoint=tiny_checkpoint, ngrams=2, all_ngrams=True, fast_inference=True, ngram_pooling="mean",
              embedding_prefix="", devices=["cpu"])
    y = np.tile(["a", "b", "c", "b"], 5)
    m = AugLinearClassifier(**kw).fit(X, y, verbose=False)
    _check_scores(m, X)
    assert set(m.predict(X)) <= set("abc") and m.predict_proba(X).shape == (len(X), 3)

    Y = np.tile([[1, 0], [0, 1], [1, 1], [0, 0]], (5, 1))
    m = AugLinearClassifier(**kw, linear_model=TorchLinear(max_epochs=20)).fit(
        X, Y, verbose=False, eval_set=(X[:4], Y[:4]))
    _check_scores(m, X)
    assert m.predict(X).shape == Y.shape and m.predict_proba(X).shape == Y.shape

    r = AugLinearRegressor(**kw).fit(X, np.tile([3.0, 5.0, 3.5, 4.0], 5), verbose=False)
    _check_scores(r, X)
    assert r.predict(X).shape == (len(X),)


@pytest.mark.parametrize("mode", ["ngram_bags", "documents"])
def test_fast_finetune(tiny_checkpoint, mode):
    X = TEXTS[:4] * 5
    y = np.tile([1, 0, 1, 0], 5)
    m = AugLinearClassifier(checkpoint=tiny_checkpoint, ngrams=2, all_ngrams=True, fast_inference=True,
                            ngram_pooling="mean", embedding_prefix="", devices=["cpu"], finetune=mode,
                            finetune_kwargs=dict(lr=1e-3, batch_size=4, bag_size=8, min_steps=5))
    m.fit(X, y, verbose=False)
    assert m.finetune_info_["steps"] >= 5
    _check_scores(m, X)


def test_fit_linear_refit(tiny_checkpoint):
    X = TEXTS[:4] * 5
    y = np.tile([1, 0, 1, 0], 5)
    m = AugLinearClassifier(checkpoint=tiny_checkpoint, ngrams=1, fast_inference=True, embedding_prefix="",
                            devices=["cpu"]).fit(X, y, verbose=False)
    m.fit_linear(linear_model=TorchLinear(lr=1e-2, max_epochs=5))
    assert isinstance(m.linear, TorchLinear)
    _check_scores(m, X)


def test_tokenize_strings_composed_matches_direct():
    """n-grams tokenized from their words (fast path) equal tokenizing each n-gram directly, incl. truncation."""
    from transformers import AutoTokenizer

    from imodelsx.auglinear import fast

    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    rng = np.random.default_rng(0)
    words = ["the", "cat", "naïve", "über", "x" * 90, "123", ",", "don", "'", "t", "日本", "😀"]
    grams = sorted({" ".join(rng.choice(words, rng.integers(1, 3))) for _ in range(3000)})
    grams = grams * 30  # enough strings for the fast path to be tried
    fd, od = fast._tokenize_direct(tok, grams, max_length=16)
    fc, oc = fast._tokenize_composed(tok, grams, 16)
    assert np.array_equal(fd, fc) and np.array_equal(od, oc)
    ft, ot = fast.tokenize_strings(tok, grams, max_length=16, check=1000)
    assert np.array_equal(fd, ft) and np.array_equal(od, ot)


def test_ngram_bags_dedup_same_samples():
    """dedup=True returns each distinct sampled n-gram once plus an index; expanding it gives the same samples."""
    import scipy.sparse as sp

    from imodelsx.auglinear import fast

    rng = np.random.default_rng(0)
    V, D = 300, 50
    C = sp.random(D, V, density=0.2, format="csr", random_state=0, data_rvs=lambda n: rng.integers(1, 5, n)).astype(np.float32)
    lens = rng.integers(1, 20, V)
    off = np.concatenate([[0], np.cumsum(lens)])
    flat = rng.integers(5, 1000, off[-1]).astype(np.int32)

    def rows(groups, n):
        R = {}
        for idx, T, m, L in groups:
            for r, j in enumerate(idx.tolist()):
                R[j] = tuple(T[r, : L[r]].tolist())
        return [R[j] for j in range(n)]

    docs = np.arange(20)
    a = fast.NgramBags(C, flat, off, 16, 0, seed=3).batch(docs)
    g, inv, n_u = fast.NgramBags(C, flat, off, 16, 0, seed=3, dedup=True).batch(docs)
    ra, ru = rows(a, len(docs) * 16), rows(g, n_u)
    assert n_u < len(docs) * 16
    assert ra == [ru[j] for j in inv.tolist()]


def test_ngram_bags_keep_prefixed_ngrams_whole():
    """With an embedding prefix every n-gram is longer than 16 tokens; the default limit keeps each one whole, so every
    sampled sequence is a full prefixed n-gram (a fixed 16 left the prefix's first 15 tokens and the end token)."""
    import scipy.sparse as sp

    from imodelsx.auglinear import fast

    prefix = list(range(100, 120))  # 20 prefix tokens, then 1-3 n-gram tokens and an end token
    seqs = [prefix + [500 + j] * (1 + j % 3) + [2] for j in range(30)]
    off = np.concatenate([[0], np.cumsum([len(q) for q in seqs])])
    flat = np.concatenate(seqs).astype(np.int32)
    C = sp.csr_matrix(np.ones((4, 30), np.float32))
    k = fast.default_ngram_max_tokens(off)
    assert k == max(len(q) for q in seqs)
    whole = {tuple(q) for q in seqs}
    got = [tuple(T[r, : L[r]].tolist()) for _, T, _, L in fast.NgramBags(C, flat, off, 8, 0, max_tok=k).batch(np.arange(4))
           for r in range(len(L))]
    assert len(got) == 32 and set(got) <= whole
    pk = fast.NgramBags(C, flat, off, 8, 0, max_tok=k, pack=True).batch(np.arange(4))
    T, first, L = pk["T"].reshape(-1), pk["first"], pk["L"]
    assert {tuple(T[a: a + n].tolist()) for a, n in zip(first.tolist(), L.tolist())} <= whole
    old = [tuple(T[r, : L[r]].tolist()) for _, T, _, L in fast.NgramBags(C, flat, off, 8, 0, max_tok=16).batch(np.arange(4))
           for r in range(len(L))]
    assert not set(old) & whole  # the old fixed limit lost the n-gram


def test_packed_ngrams_match_one_by_one():
    """pack=True: n-grams packed into rows (block mask, restarting positions) give the same pooled embeddings."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    from imodelsx.auglinear import fast

    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    enc = AutoModel.from_pretrained("bert-base-uncased").float().eval()
    X = ["the quick brown fox jumps over the lazy dog", "new york city is big", "hello world, hello again!"] * 3
    vocab, C = fast.count_ngrams(X)
    flat, off = fast.tokenize_strings(tok, vocab)
    how = fast._packing_mode(enc, tok, torch.device("cpu"), "mean")
    assert how is not None and how[0] is False  # BERT attends both ways
    g, inv, n = fast.NgramBags(C, flat, off, 8, tok.pad_token_id, seed=1, dedup=True).batch(np.arange(4))
    pk, inv2, n2 = fast.NgramBags(C, flat, off, 8, tok.pad_token_id, seed=1, dedup=True, pack=True).batch(np.arange(4))
    assert n == n2 and torch.equal(inv, inv2) and pk["T"].shape[0] < n
    with torch.no_grad():
        ref = torch.empty(n, enc.config.hidden_size)
        for idx, T, m, L in g:
            ref[idx] = fast._pool(enc(input_ids=T, attention_mask=m).last_hidden_state, L, "mean")
        e = fast._pool_packed(fast._packed_forward(enc, enc, pk, how, "cpu"), pk, "mean")
    assert torch.allclose(e, ref, atol=1e-4)


def test_compile_failure_falls_back(monkeypatch):
    """If torch.compile is missing or fails, the plain module runs instead (with a warning)."""
    import torch

    from imodelsx.auglinear import fast

    mod = torch.nn.Linear(3, 2)
    x = torch.randn(4, 3)

    def broken(m, **kw):
        def f(*a, **k):
            raise RuntimeError("no triton")
        return f

    monkeypatch.setattr(torch, "compile", broken)
    run = fast._Compiled(mod, True)
    with pytest.warns(UserWarning, match="torch.compile unavailable"):
        assert torch.equal(run(x), mod(x))
    assert run.fn is None and torch.equal(run(x), mod(x))
    monkeypatch.delattr(torch, "compile")
    assert torch.equal(fast._Compiled(mod, True)(x), mod(x))


def test_pool_and_fold_match_numpy():
    """pool_counts and fold_blocks (torch, GPU when present) equal plain numpy products."""
    import scipy.sparse as sp
    import torch

    from imodelsx.auglinear import fast

    rng = np.random.default_rng(0)
    C = sp.random(50, 700, density=0.05, format="csr", random_state=0).astype(np.float32)
    E = rng.standard_normal((700, 16)).astype(np.float16)
    ref = (C @ E.astype(np.float32)) / np.maximum(np.asarray(C.sum(1)).ravel(), 1)[:, None]
    W, b = rng.standard_normal((3, 16)), rng.standard_normal(3)
    mu, sd = rng.standard_normal(16), rng.random(16) + 0.5
    cref = E.astype(np.float64) @ (W / sd[None, :]).T
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        assert np.allclose(fast.pool_counts(C, E, block=256, device=dev), ref, atol=1e-4)
        coef, const = fast.fold_blocks(E, mu, sd, W, b, block=256, device=dev)
        assert np.allclose(coef, cref, atol=1e-3) and np.allclose(const, b - (mu / sd) @ W.T, atol=1e-4)


@pytest.mark.parametrize("width", [4, 64])  # 4: most n-grams are longer than a row and go one by one
def test_shared_prefix_embeddings_match_one_by_one(width):
    """'a', 'a b1', 'a b2' share the tokens of 'a' in one row (causal encoders): same embeddings as one by one; an
    encoder that attends both ways (BERT) is detected and keeps one-by-one batches."""
    import transformers
    from transformers import AutoModel, AutoTokenizer

    from imodelsx.auglinear import fast

    X = ["the quick brown fox jumps over the lazy dog and the cat", "new york city is a big city in new york state",
         "hello world, hello again and again!"] * 2
    vocab, _ = fast.count_ngrams(X)
    for name, pooling, shared in (("gpt2", "last", True), ("gpt2", "mean", True), ("bert-base-uncased", "cls", False)):
        tok = AutoTokenizer.from_pretrained(name)
        enc = AutoModel.from_pretrained(name).float().eval()
        flat, off, pre = fast.tokenize_strings(tok, vocab, check=10, return_prefix=True)
        if pre is None:  # fewer strings than the composed path needs: compose them directly
            flat, off = fast._tokenize_composed(tok, vocab, 64)
            pre = fast._tokenize_composed.last_prefix
        mode = fast._tree_mode(enc, tok, "cpu", pooling, width)
        if not shared or int(transformers.__version__.split(".")[0]) >= 5:  # older GPT-2 code rejects 4D masks: falls back
            assert (mode is not None) == shared
        a = fast.embed_ngrams(enc, flat, off, pooling, compile=False, verbose=False).astype(np.float32)
        b = fast.embed_ngrams(enc, flat, off, pooling, compile=False, verbose=False, tok=tok, prefix=pre,
                              tree_width=width).astype(np.float32)
        cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        assert cos.min() > 0.999, (name, pooling, cos.min())


def test_min_frequency_counts_documents(tiny_checkpoint):
    """min_frequency (default 2) counts documents, the same in the fast and the plain vocabulary builders."""
    from imodelsx.auglinear import fast
    X = ["good movie good movie", "good film", "bad movie", "awful film"]
    grams, C = fast.count_ngrams(X, 2, True, min_frequency=2)
    assert sorted(grams) == ["film", "good", "movie"]  # "good movie" twice but in one document only
    assert C.shape == (4, 3)
    m = AugLinearClassifier(checkpoint=tiny_checkpoint, ngrams=2, all_ngrams=True)
    assert m.min_frequency == 2
    assert m._get_unique_ngrams_list(X) == ["film", "good", "movie"]
    with pytest.warns(UserWarning, match="keeping all n-grams"):  # nothing reaches 2 documents: keep everything
        grams1, _ = fast.count_ngrams(["a b", "c d"], 2, True, min_frequency=2)
    assert len(grams1) == 6
