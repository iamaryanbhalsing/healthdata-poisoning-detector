"""Autoencoder-like detector for multivariate anomaly scoring.

Uses PyTorch when available; falls back to a lightweight numpy PCA
reconstruction-error model so the prototype runs without torch.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import joblib

from core.config import settings

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore
    nn = None  # type: ignore
    DataLoader = None  # type: ignore
    TensorDataset = None  # type: ignore
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:
    class _AE(nn.Module):  # type: ignore[misc]
        def __init__(self, d: int, h1: int = 16, h2: int = 8):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(d, h1), nn.ReLU(),
                nn.Linear(h1, h2), nn.ReLU(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(h2, h1), nn.ReLU(),
                nn.Linear(h1, d),
            )

        def forward(self, x):
            return self.decoder(self.encoder(x))
else:
    class _AE:  # placeholder
        pass


@dataclass
class AEArtifact:
    state_dict: dict
    feature_cols: list[str]
    medians: list[float]
    means: list[float]
    stds: list[float]
    p99: float
    d: int
    # numpy fallback fields
    components: list[list[float]] | None = None
    backend: str = "torch"


class AutoencoderDetector:
    def __init__(self) -> None:
        self.model: object | None = None
        self.feature_cols: list[str] = []
        self.medians: np.ndarray | None = None
        self.means: np.ndarray | None = None
        self.stds: np.ndarray | None = None
        self.p99: float = 1.0
        self.fitted = False
        self.components: np.ndarray | None = None  # (k, d) PCA components
        self.backend: str = "torch" if TORCH_AVAILABLE else "numpy_pca"

    def _prepare(self, df: pd.DataFrame, fit: bool) -> np.ndarray:
        X = df[self.feature_cols].apply(pd.to_numeric, errors="coerce")
        if fit:
            self.medians = X.median(numeric_only=True).fillna(0.0).to_numpy(dtype=float)
            Xf = X.fillna(pd.Series(self.medians, index=self.feature_cols))
            self.means = Xf.mean().to_numpy(dtype=float)
            self.stds = Xf.std().replace(0, 1).fillna(1.0).to_numpy(dtype=float)
        assert self.medians is not None and self.means is not None and self.stds is not None
        X = X.fillna(pd.Series(self.medians, index=self.feature_cols))
        Z = (X.to_numpy(dtype=float) - self.means) / self.stds
        return Z.astype(np.float32)

    def fit(self, df: pd.DataFrame, feature_cols: list[str]) -> "AutoencoderDetector":
        np.random.seed(settings.seed)
        self.feature_cols = list(feature_cols)
        Z = self._prepare(df, fit=True)
        d = Z.shape[1]
        if TORCH_AVAILABLE:
            self.backend = "torch"
            torch.manual_seed(settings.seed)
            self.model = _AE(d, settings.ae_hidden_1, settings.ae_hidden_2)
            rng = np.random.default_rng(settings.seed)
            idx = np.arange(len(Z))
            rng.shuffle(idx)
            split = max(1, int(len(idx) * 0.8))
            tr_idx, va_idx = idx[:split], idx[split:]
            Xtr = torch.tensor(Z[tr_idx])
            Xva = torch.tensor(Z[va_idx]) if len(va_idx) > 0 else torch.tensor(Z[tr_idx])
            ds = TensorDataset(Xtr)
            dl = DataLoader(ds, batch_size=min(settings.ae_batch_size, len(ds)), shuffle=True)
            opt = torch.optim.Adam(self.model.parameters(), lr=settings.ae_lr)
            loss_fn = nn.MSELoss()
            best = float("inf")
            patience = settings.ae_patience
            bad = 0
            best_state = None
            for _epoch in range(settings.ae_epochs):
                self.model.train()
                for (xb,) in dl:
                    opt.zero_grad()
                    recon = self.model(xb)
                    loss = loss_fn(recon, xb)
                    loss.backward()
                    opt.step()
                self.model.eval()
                with torch.no_grad():
                    recon = self.model(Xva)
                    va_loss = float(loss_fn(recon, Xva).item())
                if va_loss < best - 1e-6:
                    best = va_loss
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
            if best_state is not None:
                self.model.load_state_dict(best_state)
            self.model.eval()
            with torch.no_grad():
                recon = self.model(torch.tensor(Z))
                mse = torch.mean((recon - torch.tensor(Z)) ** 2, dim=1).numpy()
        else:
            # Numpy PCA reconstruction-error fallback.
            # Captures multivariate correlations; anomalies reconstruct poorly.
            self.backend = "numpy_pca"
            # center (already standardized, but be safe)
            Zc = Z - Z.mean(axis=0, keepdims=True)
            # SVD
            # Use economy SVD on covariance via numpy.linalg.svd
            try:
                _, S, Vt = np.linalg.svd(Zc, full_matrices=False)
            except Exception:
                # fallback to identity components
                Vt = np.eye(min(d, d), d, dtype=np.float32)
            k = min(max(2, d // 2), 8, Vt.shape[0])
            self.components = Vt[:k].astype(np.float32)  # (k,d)
            proj = Zc @ self.components.T  # (n,k)
            recon = proj @ self.components  # (n,d)
            mse = np.mean((recon - Zc) ** 2, axis=1)
            self.model = None

        self.p99 = float(np.percentile(mse, 99))
        if self.p99 <= 1e-12:
            self.p99 = float(np.max(mse)) if np.max(mse) > 0 else 1.0
        self.fitted = True
        return self

    def _reconstruct(self, Z: np.ndarray) -> np.ndarray:
        if self.backend == "torch" and TORCH_AVAILABLE and self.model is not None:
            self.model.eval()
            with torch.no_grad():
                recon = self.model(torch.tensor(Z)).numpy()
            return recon
        assert self.components is not None
        Zc = Z - Z.mean(axis=0, keepdims=True)
        # For scoring, use stored transform relative to fit mean approximation:
        # better to use the same centering as fit (means already applied in _prepare).
        # We'll store mean-center offset by using components directly on Z.
        # Recompute using Z centered by its own mean? No - that leaks. Use zero-center assumption after standardization.
        # Z is already standardized using reference means/stds; treat as centered.
        proj = Z @ self.components.T
        return proj @ self.components

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("AutoencoderDetector not fit")
        Z = self._prepare(df, fit=False)
        recon = self._reconstruct(Z)
        mse = np.mean((recon - Z) ** 2, axis=1)
        s = np.clip(mse / self.p99, 0.0, 1.0)
        return s

    def per_feature_error(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return per-feature absolute reconstruction error for explanation."""
        if not self.fitted:
            raise RuntimeError("AutoencoderDetector not fit")
        Z = self._prepare(df, fit=False)
        recon = self._reconstruct(Z)
        err = np.abs(recon - Z)
        return pd.DataFrame(err, columns=self.feature_cols, index=df.index)

    def save(self, path: str) -> None:
        artifact = AEArtifact(
            state_dict={k: v.cpu() for k, v in self.model.state_dict().items()} if (self.backend == "torch" and self.model is not None) else {},
            feature_cols=self.feature_cols,
            medians=self.medians.tolist() if self.medians is not None else [],
            means=self.means.tolist() if self.means is not None else [],
            stds=self.stds.tolist() if self.stds is not None else [],
            p99=self.p99,
            d=len(self.feature_cols),
            components=self.components.tolist() if self.components is not None else None,
            backend=self.backend,
        )
        joblib.dump(artifact, path)

    @staticmethod
    def load(path: str) -> "AutoencoderDetector":
        artifact: AEArtifact = joblib.load(path)
        det = AutoencoderDetector()
        det.feature_cols = artifact.feature_cols
        det.medians = np.array(artifact.medians, dtype=float)
        det.means = np.array(artifact.means, dtype=float)
        det.stds = np.array(artifact.stds, dtype=float)
        det.p99 = artifact.p99
        det.backend = getattr(artifact, "backend", "torch")
        det.components = np.array(artifact.components, dtype=np.float32) if getattr(artifact, "components", None) is not None else None
        if det.backend == "torch" and TORCH_AVAILABLE:
            det.model = _AE(artifact.d, settings.ae_hidden_1, settings.ae_hidden_2)
            det.model.load_state_dict(artifact.state_dict)
            det.model.eval()
        else:
            det.model = None
            det.backend = "numpy_pca"
        det.fitted = True
        return det
