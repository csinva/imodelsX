"""
Simple scikit-learn interface for Aug-Linear.

Augmenting Interpretable Models with LLMs during Training
Chandan Singh, Armin Askari, Rich Caruana, Jianfeng Gao
https://arxiv.org/abs/2209.11799
"""
from collections import Counter
from numpy.typing import ArrayLike
import numpy as np
import numpy.linalg
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV, Ridge
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import StandardScaler, QuantileTransformer
import transformers
import imodelsx.auglinear.embed
from tqdm import tqdm
import os
from copy import deepcopy
from typing import Dict
import os.path
from typing import List
import warnings
import pickle as pkl
import inspect
import time
import sklearn.base
from os.path import join
import torch
from sklearn.exceptions import ConvergenceWarning
from imodelsx.auglinear.embed import _clean_np_array

device = "cuda" if torch.cuda.is_available() else "cpu"


class AugLinear(BaseEstimator):
    def __init__(
        self,
        checkpoint: str = "bert-base-uncased",
        layer: str = "last_hidden_state",
        ngrams: int = 2,
        all_ngrams: bool = False,
        min_frequency: int = 2,
        tokenizer_ngrams=None,
        random_state=None,
        normalize_embs=False,
        cache_embs_dir: str = None,
        fit_with_ngram_decomposition=True,
        embedding_prefix="Represent the short phrase for sentiment classification: ",
        embedding_suffix="",
        embedding_ngram_strategy='mean',
        zeroshot_class_dict: Dict[int, str] = None,
        zeroshot_strategy: str = 'pos_class',
        prune_stopwords: bool = False,
        fast_inference: bool = False,
        ngram_pooling: str = "sum",
        embedding_pooling: str = "mean",
        embedding_dim: int = None,
        finetune: str = None,
        finetune_kwargs: dict = None,
        linear_model=None,
        devices=None,
    ):
        """AugLinear Class - use either AugLinearClassifier or AugLinearRegressor rather than initializing this class directly.

        Parameters
        ----------
        checkpoint: str
            Name of model checkpoint (i.e. to be fetch by huggingface)
        layer: str
            Name of layer to extract embeddings from
        ngrams
            Order of ngrams to extract. 1 for unigrams, 2 for bigrams, etc.
        all_ngrams
            Whether to use all order ngrams <= ngrams argument
        min_frequency
            keep only n-grams that occur in at least this many training documents (default 2). N-grams seen in a
            single document add little accuracy but make up most of the vocabulary, so this shrinks the n-gram
            dictionary several-fold and speeds up fitting and inference. Use 1 to keep every n-gram.
        tokenizer_ngrams
            if None, defaults to spacy English tokenizer
        random_state
            random seed for fitting
        normalize_embs
            whether to normalize embeddings before fitting linear model
        cache_embs_dir: str = None,
            if not None, directory to save embeddings into
        fit_with_ngram_decomposition
            whether to fit to aug-linear style (using sum of embeddings of each ngram)
            if False, fits a typical model and uses ngram decomposition only for prediction / testing
            Usually, setting this to False will considerably impede performance
        embedding_prefix
            if checkpoint is an instructor/autoregressive model, prepend this prompt
        embedding_suffix
            if checkpoint is an autoregressive model, append this prompt
        embedding_ngram_strategy
            'mean': compute mean over ngram tokens
            'next_token_distr': use next token distribution as an embedding (requires AutoModelForCausalLM checkpoint)
        zeroshot_class_dict
            Maps class numbers to names of the class to use to compute the embedding
            Ex. {0: 'negative', 1: 'positive'}
        zeroshot_strategy
            'pos_class' or 'difference'
        prune_stopwords
            Whether to prune stopwords and ngrams with length < 3
        fast_inference
            If True, use the fast n-gram dictionary path (recommended for large datasets): n-grams are words
            (\\w+ runs) and single punctuation characters, each distinct training n-gram is embedded once (batched,
            no padding, over all `devices`), features are standardized, and after fitting the model is compiled into
            a hashed n-gram dictionary (imodelsx.auglinear.fastdict.FastDict) that scores raw text on CPU without the
            LM (about 200 MiB of text per second per core). n-grams unseen in training are dropped at test time.
            Supports ngrams <= 2 and multi-label targets (y as a 0/1 matrix).
        ngram_pooling
            (fast_inference) 'sum' of the n-gram embeddings of a document (as in the paper) or 'mean'
            (divided by the number of n-grams; usually better for long documents)
        embedding_pooling
            (fast_inference or finetune) how an n-gram's token states become its embedding: 'mean', 'last'
            (last token, e.g. for Qwen3-Embedding) or 'cls'
        embedding_dim
            (fast_inference) keep only the first embedding_dim dimensions (Matryoshka embeddings)
        finetune
            None, 'documents' or 'ngram_bags': fine-tune the LM on the training labels before embedding the n-grams.
            'documents' trains on whole documents; 'ngram_bags' trains on bags of n-grams sampled from each
            document and averaged, i.e. the Aug-Linear model itself end to end (usually the better choice).
            Only the training data passed to fit is used.
        finetune_kwargs
            Options for imodelsx.auglinear.fast.finetune_encoder, e.g. dict(lr=2e-5, epochs=1, batch_size=64,
            bag_size=64, min_steps=600, optimizer='adamw8bit', grad_checkpointing=True)
        linear_model
            Estimator fit on the (standardized) document features; it must expose coef_ and intercept_ after fit,
            and may take fit(X, y, eval_set=(X_val, y_val)). Default: LogisticRegressionCV (classification),
            RidgeCV (regression), imodelsx.auglinear.linear.TorchLinear (multi-label). For classification the
            targets it sees are class indices 0..n_classes-1 (multi-label: the 0/1 matrix).
        devices
            (fast_inference) torch devices for the LM, e.g. ['cuda:0', 'cuda:1']; default: all visible GPUs, else CPU
        """
        self.checkpoint = checkpoint
        self.ngrams = ngrams
        if tokenizer_ngrams == None and not fast_inference:
            from spacy.lang.en import English
            self.tokenizer_ngrams = English().tokenizer
        else:
            self.tokenizer_ngrams = tokenizer_ngrams
        self.layer = layer
        self.random_state = random_state
        self.all_ngrams = all_ngrams
        self.min_frequency = min_frequency
        self.normalize_embs = normalize_embs
        self.cache_embs_dir = cache_embs_dir
        self.fit_with_ngram_decomposition = fit_with_ngram_decomposition
        self.embedding_prefix = embedding_prefix
        self.embedding_suffix = embedding_suffix
        self.embedding_ngram_strategy = embedding_ngram_strategy
        self.zeroshot_class_dict = zeroshot_class_dict
        self.zeroshot_strategy = zeroshot_strategy
        self.prune_stopwords = prune_stopwords
        self.fast_inference = fast_inference
        self.ngram_pooling = ngram_pooling
        self.embedding_pooling = embedding_pooling
        self.embedding_dim = embedding_dim
        self.finetune = finetune
        self.finetune_kwargs = finetune_kwargs
        self.linear_model = linear_model
        self.devices = devices

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        verbose=True,
        cache_linear_coefs: bool = True,
        batch_size: int = 8,
        eval_set=None,
    ):
        """Extract embeddings then fit linear model

        Parameters
        ----------
        X: ArrayLike[str]
        y: ArrayLike[str]
        cache_linear_coefs
            Whether to compute and cache linear coefs into self.coefs_dict_
        batch_size, optional
            if not None, batch size to pass while calculating embeddings
        eval_set, optional
            (fast_inference) (X_val, y_val), passed on (as features) to a linear_model whose fit takes eval_set,
            e.g. for early stopping
        """
        if self.fast_inference:
            return self._fit_fast(X, y, eval_set=eval_set, verbose=verbose)
        if self.finetune is not None:
            raise ValueError("finetune requires fast_inference=True")

        # metadata
        if isinstance(self, ClassifierMixin):
            self.classes_ = unique_labels(y)
        if self.random_state is not None:
            np.random.seed(self.random_state)

        # set up model
        if verbose:
            print("initializing model...")
        model, tokenizer_embeddings = self._get_model_and_tokenizer()

        # if zero-shot, then set linear and return
        if self.zeroshot_class_dict is not None:
            self._fit_zeroshot(model, tokenizer_embeddings, verbose=verbose)
            return self

        # get embs
        if verbose:
            print("calculating embeddings...")
        if self.cache_embs_dir is not None and os.path.exists(
            os.path.join(self.cache_embs_dir, "embs_train.pkl")
        ):
            embs = pkl.load(
                open(os.path.join(self.cache_embs_dir, "embs_train.pkl"), "rb")
            )
        else:
            embs = self._get_embs(
                X, model, tokenizer_embeddings, batch_size, summed=True)
            if self.cache_embs_dir is not None:
                os.makedirs(self.cache_embs_dir, exist_ok=True)
                pkl.dump(
                    embs,
                    open(os.path.join(self.cache_embs_dir, "embs_train.pkl"), "wb"),
                )

        # normalize embs
        if self.normalize_embs:
            self.normalizer = StandardScaler()
            embs = self.normalizer.fit_transform(embs)

        # train linear
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        if verbose:
            print("set up linear model...")
        if isinstance(self, ClassifierMixin):
            self.linear = LogisticRegressionCV()
        elif isinstance(self, RegressorMixin):
            self.linear = RidgeCV()
        self.linear.fit(embs, y)

        # cache linear coefs
        if cache_linear_coefs:
            if verbose:
                print("caching linear coefs...")
            self.cache_linear_coefs(X, model, tokenizer_embeddings)

        return self

    def _get_model_and_tokenizer(self):
        if self.checkpoint.startswith("hkunlp/instructor-xl"):
            from InstructorEmbedding import INSTRUCTOR
            model = INSTRUCTOR(self.checkpoint)
            tokenizer_embeddings = None
        else:
            tokenizer_embeddings = transformers.AutoTokenizer.from_pretrained(
                self.checkpoint
            )
            if self.embedding_ngram_strategy == 'next_token_distr':
                model = transformers.AutoModelForCausalLM.from_pretrained(
                    self.checkpoint,
                    device_map="auto",
                    torch_dtype=torch.float16,
                )
            else:
                model = transformers.AutoModel.from_pretrained(
                    self.checkpoint).to(device)

        return model.eval(), tokenizer_embeddings

    def cache_linear_coefs(
        self,
        X: ArrayLike,
        model=None,
        tokenizer_embeddings=None,
        renormalize_embs_strategy: str = None,
        batch_size: int = 8,
        verbose: bool = True,
        batch_size_embs: int = 512,
    ):
        """Cache linear coefs for ngrams into a dictionary self.coefs_dict_
        If it already exists, only add linear coefs for new ngrams

        Params
        ------
        renormalize_embs_strategy
            whether to renormalize embeddings before fitting linear model
            (useful if getting a test set that is different from the training)
            values: 'StandardScaler', 'QuantileTransformer'
        batch_size
            batch size to use for calculating embeddings (on gpu at same time)
        batch_size_embs
            batch size to use for number of embeddings stored (on cpu at same time)
        """
        assert renormalize_embs_strategy in [
            None, "StandardScaler", "QuantileTransformer", 'None']
        model, tokenizer_embeddings = self._get_model_and_tokenizer()

        ngrams_list = self._get_unique_ngrams_list(X)

        # dont recompute ngrams we already know
        if hasattr(self, "coefs_dict_"):
            coefs_dict_old = self.coefs_dict_
        else:
            coefs_dict_old = {}
        ngrams_list = [
            ngram for ngram in ngrams_list if not ngram in coefs_dict_old]
        if len(ngrams_list) == 0 and verbose:
            print("\tNothing to update!")
            return

        def normalize_embs(embs, renormalize_embs_strategy):
            if renormalize_embs_strategy in ["StandardScaler", "QuantileTransformer"]:
                if renormalize_embs_strategy == "StandardScaler":
                    embs = StandardScaler().fit_transform(embs)
                elif renormalize_embs_strategy == "QuantileTransformer":
                    embs = QuantileTransformer().fit_transform(embs)
            elif self.normalize_embs:
                embs = self.normalizer.transform(embs)
            return _clean_np_array(embs)

        # calculate linear coefs for each ngram in ngrams_list
        if batch_size_embs is not None:
            coef_embs = self.linear.coef_.squeeze().transpose()
            n_outputs = 1 if coef_embs.ndim == 1 else coef_embs.shape[1]
            linear_coef = np.zeros(shape=(len(ngrams_list), n_outputs))
            # calculate linear coefs in batches
            for i in tqdm(range(0, len(ngrams_list), batch_size_embs)):
                embs = self._get_embs(
                    ngrams_list[i: i + batch_size_embs],
                    model,
                    tokenizer_embeddings,
                    batch_size,
                    summed=False
                )
                embs = normalize_embs(embs, renormalize_embs_strategy)
                linear_coef[i: i + batch_size_embs] = (embs @ coef_embs).reshape(
                    -1, n_outputs
                )
        else:
            embs = self._get_embs(ngrams_list, model,
                                  tokenizer_embeddings, batch_size, summed=False)
            embs = normalize_embs(embs, renormalize_embs_strategy)
            linear_coef = embs @ coef_embs

        # save coefs
        linear_coef = linear_coef.squeeze()
        self.coefs_dict_ = {
            **coefs_dict_old,
            **{ngrams_list[i]: linear_coef[i] for i in range(len(ngrams_list))},
        }
        if verbose:
            print(
                f"\tAfter caching, len(coefs_dict_)={len(self.coefs_dict_)}, up from {len(coefs_dict_old)}")

    def _get_embs(self, X: List[str], model, tokenizer_embeddings, batch_size=8, summed=True):
        '''
        Returns
        -------
        embs: np.array
            num_examples x embedding_size
        '''
        kwargs = dict(
            model=model, tokenizer_embeddings=tokenizer_embeddings, tokenizer_ngrams=self.tokenizer_ngrams,
            checkpoint=self.checkpoint, layer=self.layer, batch_size=batch_size,
            embedding_prefix=self.embedding_prefix, embedding_suffix=self.embedding_suffix,
            prune_stopwords=self.prune_stopwords,
            embedding_strategy=self.embedding_ngram_strategy
        )

        if summed:
            embs = []
            for x in tqdm(X):
                emb = imodelsx.auglinear.embed.embed_and_sum_function(
                    x,
                    ngrams=self.ngrams,
                    all_ngrams=self.all_ngrams,
                    fit_with_ngram_decomposition=self.fit_with_ngram_decomposition,
                    **kwargs,
                )
                embs.append(emb["embs"])
            return _clean_np_array(np.array(embs).squeeze())
        else:
            # get embedding for a list of ngrams
            embs = imodelsx.auglinear.embed.embed_and_sum_function(
                X, ngrams=None, fit_with_ngram_decomposition=False, sum_embeddings=False, **kwargs,
            )["embs"]
            embs = np.array(embs).squeeze()
            assert embs.shape[0] == len(X)
            return _clean_np_array(embs)

    def _get_unique_ngrams_list(self, X):
        df = Counter()  # number of documents each n-gram occurs in (as in fast.count_ngrams)
        for x in X:
            df.update(set(imodelsx.util.generate_ngrams_list(
                x,
                ngrams=self.ngrams,
                tokenizer_ngrams=self.tokenizer_ngrams,
                all_ngrams=self.all_ngrams,
                prune_stopwords=self.prune_stopwords,
            )))
        keep = [g for g, c in df.items() if c >= self.min_frequency]
        if not keep and df:
            warnings.warn(f"no n-gram occurs in {self.min_frequency} or more documents; keeping all n-grams")
            keep = list(df)
        return sorted(keep)

    def predict(self, X, warn=True):
        """For regression returns continuous output.
        For classification, returns discrete output.
        """

        check_is_fitted(self)
        if self.fast_inference:
            scores = self.decision_function(X)
            if isinstance(self, RegressorMixin):
                return scores
            if self.multilabel_:
                return (scores > 0).astype(int)
            if scores.ndim == 1:
                return self.classes_[(scores > 0).astype(int)]
            return self.classes_[np.argmax(scores, axis=1)]
        preds = self._predict_cached(X, warn=warn) + self.linear.intercept_
        if isinstance(self, RegressorMixin):
            return preds
        elif isinstance(self, ClassifierMixin):
            # multiclass classification
            if preds.ndim > 1:
                return self.classes_[np.argmax(preds, axis=1)]
            else:
                return self.classes_[(preds > 0).astype(int)]

    def predict_proba(self, X, warn=True):
        if not isinstance(self, ClassifierMixin):
            raise Exception("predict_proba only available for Classifier")
        check_is_fitted(self)
        if self.fast_inference:
            scores = self.decision_function(X)
            if self.multilabel_:
                return 1 / (1 + np.exp(-scores))
            preds = scores
        else:
            preds = self._predict_cached(X, warn=warn) + self.linear.intercept_
        if preds.ndim == 1:
            logits = np.column_stack((np.zeros(len(preds)), preds))
        else:  # multiclass classification
            logits = preds
        return softmax(logits, axis=1)

    def _predict_cached(self, X, warn=False):
        """Predict only the cached coefs in self.coefs_dict_"""
        assert hasattr(self, "coefs_dict_"), "coefs are not cached!"
        preds = []
        n_unseen_ngrams = 0
        n_classes = len(self.classes_) if isinstance(self, ClassifierMixin) else 1
        for x in X:
            if n_classes > 2:
                pred = np.zeros(n_classes)
            else:
                pred = 0
            seqs = imodelsx.util.generate_ngrams_list(
                x,
                ngrams=self.ngrams,
                tokenizer_ngrams=self.tokenizer_ngrams,
                all_ngrams=self.all_ngrams,
                prune_stopwords=self.prune_stopwords,
            )
            for seq in seqs:
                if seq in self.coefs_dict_:
                    pred += self.coefs_dict_[seq]
                else:
                    n_unseen_ngrams += 1
            preds.append(pred)
        if n_unseen_ngrams > 0 and warn:
            warnings.warn(
                f"Saw an unseen ungram {n_unseen_ngrams} times. \
For better performance, call cache_linear_coefs on the test dataset \
before calling predict."
            )
        return np.array(preds)

    # ---- fast path (fast_inference=True) ------------------------------------------------------------------------
    def _fit_fast(self, X, y, eval_set=None, verbose=True):
        from imodelsx.auglinear import fast

        if self.ngrams > 2:
            raise ValueError("fast_inference supports ngrams <= 2")
        if self.ngram_pooling not in ("sum", "mean"):
            raise ValueError("ngram_pooling must be 'sum' or 'mean'")
        if self.random_state is not None:
            np.random.seed(self.random_state)
            torch.manual_seed(self.random_state)
        X = list(X)
        self.kind_, y_enc = self._encode_y(y, fit=True)
        timings = {}
        t0 = time.time()
        self.ngrams_list_, counts = fast.count_ngrams(
            X, self.ngrams, self.all_ngrams or self.ngrams == 1, min_frequency=self.min_frequency)
        timings["count_ngrams"] = time.time() - t0
        if verbose:
            print(f"{len(self.ngrams_list_):,} distinct n-grams in {len(X):,} training documents")
        devices = self.devices or ([f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"])
        tok, enc = fast.load_encoder(self.checkpoint, devices[0])
        t0 = time.time()
        flat, off, pre = fast.tokenize_strings(tok, self.ngrams_list_, self.embedding_prefix, self.embedding_suffix,
                                               return_prefix=True)
        timings["tokenize"] = time.time() - t0
        if self.finetune is not None:
            if self.finetune not in ("documents", "ngram_bags"):
                raise ValueError("finetune must be None, 'documents' or 'ngram_bags'")
            if verbose:
                print(f"fine-tuning {self.checkpoint} on {self.finetune}...")
            t0 = time.time()
            n_out = y_enc.shape[1] if y_enc.ndim == 2 else (len(self.classes_) if self.kind_ == "multiclass" else 1)
            fast.finetune_encoder(
                enc, tok, self.kind_, y_enc, texts=X, counts=counts, flat=flat, off=off, mode=self.finetune,
                pooling=self.embedding_pooling, dim=self.embedding_dim, n_outputs=n_out,
                prefix=self.embedding_prefix, suffix=self.embedding_suffix,
                seed=self.random_state or 0, verbose=verbose, **(self.finetune_kwargs or {}))
            enc.to(torch.bfloat16)
            timings["finetune"] = time.time() - t0
            self.finetune_info_ = fast.finetune_encoder.last_info
        if verbose:
            print("embedding n-grams...")
        t0 = time.time()
        self.ngram_embs_ = fast.embed_ngrams(enc, flat, off, self.embedding_pooling, self.embedding_dim,
                                             devices=[torch.device(d) for d in devices], tok=tok, prefix=pre,
                                             verbose=verbose)
        timings["embed"] = time.time() - t0
        del enc, flat, off
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._features_train = fast.pool_counts(counts, self.ngram_embs_, mean=self.ngram_pooling == "mean",
                                                device=self._array_device())
        self._y_train = y_enc
        t0 = time.time()
        self.fit_linear(eval_set=eval_set, verbose=verbose)
        timings["fit_linear"] = time.time() - t0
        self.timings_ = timings
        return self

    def _encode_y(self, y, fit=False):
        """-> (kind, targets for the linear model: floats, class indices, or a 0/1 matrix)."""
        if isinstance(self, RegressorMixin):
            return "regression", np.asarray(y, np.float64)
        y = np.asarray(y)
        if fit:
            self.multilabel_ = y.ndim == 2
            self.classes_ = np.arange(y.shape[1]) if self.multilabel_ else unique_labels(y)
        if self.multilabel_:
            return "multilabel", y.astype(np.float32)
        idx = np.searchsorted(self.classes_, y)
        if np.any(idx >= len(self.classes_)) or np.any(self.classes_[np.minimum(idx, len(self.classes_) - 1)] != y):
            raise ValueError("eval_set contains labels not seen in training")
        return ("binary" if len(self.classes_) == 2 else "multiclass"), idx

    def transform(self, X):
        """(fast_inference) Document features: sum or mean of the embeddings of the document's training n-grams."""
        from imodelsx.auglinear import fast

        check_is_fitted(self, "ngram_embs_")
        counts = fast.count_ngrams(list(X), self.ngrams, self.all_ngrams or self.ngrams == 1, vocab=self._vocab_index())
        return fast.pool_counts(counts, self.ngram_embs_, mean=self.ngram_pooling == "mean", device=self._array_device())

    def _array_device(self):
        """Device for the large array products (document features, folding): the first of `devices`, else a GPU if
        available. Lists or tuples of devices only; on any GPU error the products fall back to CPU."""
        devs = getattr(self, "devices", None)
        return devs[0] if devs else None

    def _vocab_index(self):
        if getattr(self, "_vocab_index_", None) is None:
            self._vocab_index_ = {g: j for j, g in enumerate(self.ngrams_list_)}
        return self._vocab_index_

    def fit_linear(self, linear_model=None, eval_set=None, verbose=False):
        """(fast_inference) Refit only the linear model on the stored training features (no LM needed), e.g. to try
        another linear_model or regularization, then rebuild the n-gram dictionary."""
        from imodelsx.auglinear.fast import fold_blocks
        from imodelsx.auglinear.fastdict import FastDict
        from imodelsx.auglinear.linear import TorchLinear

        F = self._features_train
        zc = getattr(self, "_z_cache", None)
        if zc is None or zc[0] is not F:  # standardized train features: computed once, reused by every refit
            mu = F.mean(0, dtype=np.float64)
            sd = F.std(0, dtype=np.float64) + 1e-6
            zc = (F, mu, sd, ((F - mu) / sd).astype(np.float32))
            self._z_cache = zc
        _, self.mu_, self.sd_, Z = zc
        est = linear_model if linear_model is not None else self.linear_model
        if est is None:
            est = (RidgeCV() if self.kind_ == "regression" else TorchLinear(kind="multilabel")
                   if self.kind_ == "multilabel" else LogisticRegressionCV())
        else:
            est = sklearn.base.clone(est)
        kw = {}
        if eval_set is not None and "eval_set" in inspect.signature(est.fit).parameters:
            cache = getattr(self, "_eval_cache", None)
            if cache is None or cache[0] is not eval_set[0] or cache[1] is not F:  # same eval texts: reused
                Fv = self.transform(eval_set[0])
                cache = (eval_set[0], F, ((Fv - self.mu_) / self.sd_).astype(np.float32))
                self._eval_cache = cache
            Zv = cache[2]
            kw["eval_set"] = (Zv, self._encode_y(eval_set[1])[1])
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        est.fit(Z, self._y_train, **kw)
        self.linear = est
        W = np.atleast_2d(np.asarray(est.coef_, np.float64))
        b = np.atleast_1d(np.asarray(est.intercept_, np.float64))
        coef, const = fold_blocks(self.ngram_embs_, self.mu_, self.sd_, W, b, device=self._array_device())
        self.coef_ngrams_ = coef  # [n_ngrams, n_outputs]
        if getattr(self, "_gram_keys", None) is None:  # n-gram hashes: computed once, reused by every refit
            from imodelsx.auglinear.fastdict import gram_keys
            if any(g.count(" ") > 1 for g in self.ngrams_list_):
                raise ValueError("fast_inference supports unigrams and bigrams only (ngrams <= 2)")
            self._gram_keys = gram_keys(self.ngrams_list_)
        self.fastdict_ = FastDict(self.ngrams_list_, coef, const, mean=self.ngram_pooling == "mean", keys=self._gram_keys)
        self._coefs_dict_ = None
        if verbose:
            print(f"fit {type(est).__name__}; dictionary of {len(self.ngrams_list_):,} n-grams")
        return self

    def decision_function(self, X):
        """(fast_inference) Linear scores (logits) from the compiled n-gram dictionary: [n] for regression and binary
        classification, else [n, n_outputs]. Runs on CPU without the LM."""
        check_is_fitted(self, "fastdict_")
        scores, _ = self.fastdict_.score(X if isinstance(X, list) else list(X))
        return scores[:, 0] if scores.shape[1] == 1 else scores

    @property
    def coefs_dict_(self):
        """n-gram -> coefficient (a vector for multi-output models)."""
        if getattr(self, "_coefs_dict_", None) is None and hasattr(self, "coef_ngrams_"):
            c = self.coef_ngrams_[:, 0] if self.coef_ngrams_.shape[1] == 1 else self.coef_ngrams_
            self._coefs_dict_ = dict(zip(self.ngrams_list_, c))
        if getattr(self, "_coefs_dict_", None) is None:
            raise AttributeError("coefs_dict_")
        return self._coefs_dict_

    @coefs_dict_.setter
    def coefs_dict_(self, value):
        self._coefs_dict_ = value

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_vocab_index_"] = None  # rebuilt on demand
        state["_eval_cache"] = None
        state["_z_cache"] = None  # standardized features, recomputed on the next refit
        state["_gram_keys"] = None  # n-gram hashes, recomputed on the next refit
        return state

    def _fit_zeroshot(self, model, tokenizer_embeddings, verbose):
        if verbose:
            print("setting up zero-shot linear model...")
        if len(self.zeroshot_class_dict) > 2:
            raise NotImplementedError(
                'Only binary classification supported for zero-shot')
        embs_dict = {}
        for i, class_num in enumerate(self.zeroshot_class_dict):
            class_names = self.zeroshot_class_dict[class_num]
            if not isinstance(class_names, list):
                class_names = [class_names]
            embs_class = (
                self._get_embs(
                    class_names,
                    model, tokenizer_embeddings,
                    summed=False,
                )
                .reshape((len(class_names), -1))
                .mean(axis=0).squeeze()
            )
            embs_dict[i] = deepcopy(embs_class)

        # take pos class or take difference?
        if self.zeroshot_strategy == 'pos_class':
            emb = embs_dict[1].squeeze()
        elif self.zeroshot_strategy == 'difference':
            emb = (embs_dict[1] - embs_dict[0]).squeeze()

        # set up linear model
        if isinstance(self, ClassifierMixin):
            self.linear = LogisticRegression()
        elif isinstance(self, RegressorMixin):
            self.linear = Ridge()
        self.linear.coef_ = emb / np.linalg.norm(emb)  # - embs[0]
        # self.linear.coef_ -= np.mean(self.linear.coef_)
        # self.linear.coef_ /= np.max(np.abs(self.linear.coef_))
        self.linear.intercept_ = 0  # -np.mean(np.abs(self.linear.coef_))
        return self


class AugLinearRegressor(RegressorMixin, AugLinear):
    ...


class AugLinearClassifier(ClassifierMixin, AugLinear):
    ...
