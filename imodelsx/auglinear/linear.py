"""A linear model trained with AdamW in PyTorch, for many documents or many outputs (multi-label), where
scikit-learn's LogisticRegressionCV is slow. Follows the Luxical 2.0 probe protocol: AdamW, batch 4,096, early stopping
on the validation loss (patience 10) when an eval_set is given."""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator


class TorchLinear(BaseEstimator):
    """Linear model y = X W^T + b, trained with AdamW.

    kind: 'auto' (from y: float -> regression, 1-d ints -> multiclass/binary, 2-d 0/1 -> multilabel), 'regression',
    'binary', 'multiclass' or 'multilabel'. fit(X, y, eval_set=(X_val, y_val)) keeps the weights with the lowest
    validation loss and stops after `patience` epochs without improvement; without eval_set it trains max_epochs.
    After fit: coef_ [n_outputs, d], intercept_ [n_outputs] (binary: one output, the logit of class 1)."""

    def __init__(self, kind: str = "auto", lr: float = 1e-2, weight_decay: float = 0.0, batch_size: int = 4096,
                 max_epochs: int = 200, patience: int = 10, seed: int = 0, device=None):
        self.kind = kind
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        self.device = device

    def _kind(self, y):
        if self.kind != "auto":
            return self.kind
        y = np.asarray(y)
        if y.ndim == 2:
            return "multilabel"
        if np.issubdtype(y.dtype, np.floating) and not np.all(np.isin(y, (0, 1))):
            return "regression"
        return "binary" if len(np.unique(y)) <= 2 else "multiclass"

    def _loss(self, logits, y):
        if self.kind_ == "multiclass":
            return F.cross_entropy(logits, y)
        if self.kind_ == "regression":
            return F.mse_loss(logits, y)
        return F.binary_cross_entropy_with_logits(logits, y)

    def _y(self, y):
        y = np.asarray(y)
        if self.kind_ == "multiclass":
            return torch.as_tensor(y, dtype=torch.long)
        y = torch.as_tensor(y.astype(np.float32))
        return y[:, None] if y.ndim == 1 else y

    def fit(self, X, y, eval_set=None):
        dev = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.kind_ = self._kind(y)
        X = torch.as_tensor(np.asarray(X, np.float32))
        Y = self._y(y)
        n_out = int(Y.max()) + 1 if self.kind_ == "multiclass" else Y.shape[1]
        g = torch.Generator().manual_seed(self.seed)
        lin = torch.nn.Linear(X.shape[1], n_out)
        with torch.no_grad():  # (init.normal_ takes no generator before torch 2.2)
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * (X.shape[1] ** -0.5 * 0.01))
        torch.nn.init.zeros_(lin.bias)
        lin = lin.to(dev)
        opt = torch.optim.AdamW(lin.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        rng = np.random.default_rng(self.seed)
        bs = max(1, min(self.batch_size, len(X) // 4 or 1))
        if eval_set is not None:
            Xv = torch.as_tensor(np.asarray(eval_set[0], np.float32)).to(dev)
            Yv = self._y(eval_set[1]).to(dev)
        best, best_state, bad = float("inf"), None, 0
        self.n_epochs_ = 0
        for epoch in range(self.max_epochs):
            lin.train()
            perm = rng.permutation(len(X))
            for i in range(0, len(X) - bs + 1, bs):  # full batches only
                b = torch.from_numpy(perm[i: i + bs])
                loss = self._loss(lin(X[b].to(dev)), Y[b].to(dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.n_epochs_ = epoch + 1
            if eval_set is None:
                continue
            lin.eval()
            with torch.no_grad():
                vl = float(self._loss(lin(Xv), Yv))
            if vl < best:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in lin.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            lin.load_state_dict(best_state)
        self.best_val_loss_ = best if eval_set is not None else None
        self.coef_ = lin.weight.detach().cpu().numpy().astype(np.float64)
        self.intercept_ = lin.bias.detach().cpu().numpy().astype(np.float64)
        return self

    def decision_function(self, X):
        return np.asarray(X, np.float64) @ self.coef_.T + self.intercept_
