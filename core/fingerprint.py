"""Exact and near-duplicate fingerprinting."""
from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd

from core.config import settings


def _canonical_row_string(row: pd.Series, cols: list[str]) -> str:
    parts = []
    for c in cols:
        v = row.get(c)
        if pd.isna(v):
            parts.append("")
        else:
            parts.append(str(v).strip().lower())
    return "|".join(parts)


def exact_hashes(df: pd.DataFrame, cols: list[str] | None = None) -> pd.Series:
    cols = cols or [c for c in df.columns if c != "record_id"]
    hashes = []
    for _, row in df[cols].iterrows():
        s = _canonical_row_string(row, cols)
        hashes.append(hashlib.sha256(s.encode("utf-8")).hexdigest())
    return pd.Series(hashes, index=df.index, name="row_hash")


def flag_exact_duplicates(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Return DataFrame with row_hash and is_exact_duplicate flags."""
    out = df.copy()
    out["row_hash"] = exact_hashes(out, cols)
    # mark all occurrences that share a hash with another row
    dup_mask = out["row_hash"].duplicated(keep=False)
    out["is_exact_duplicate"] = dup_mask
    return out


def flag_near_duplicates_by_jitter(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    rel_tol: float = 0.03,
) -> pd.DataFrame:
    """Catch near-duplicates created by small numeric jitter (e.g. ±2%).

    This complements LSH distance matching. It flags pairs where all compared
    numeric fields are within rel_tol (relative) and non-numeric key fields match.
    """
    out = df.copy()
    numeric_cols = numeric_cols or ["age", "hr", "sbp", "dbp", "temp_c", "spo2", "rr"]
    numeric_cols = [c for c in numeric_cols if c in out.columns]
    key_cols = [c for c in ["patient_id", "sex", "admit_ts", "diag_ts", "med_ts", "discharge_ts", "diagnosis_code", "site_id"] if c in out.columns]

    n = len(out)
    is_near = out.get("is_near_duplicate", pd.Series([False] * n, index=out.index)).fillna(False).astype(bool).to_numpy(copy=True)
    near_of = out.get("near_dup_of", pd.Series([None] * n, index=out.index)).tolist()
    ids = out["record_id"].astype(str).tolist() if "record_id" in out.columns else [str(i) for i in range(n)]

    # Build candidate groups by key cols to avoid O(n^2) full scan when possible.
    if key_cols:
        grp = out[key_cols].astype(str).fillna("").agg("|".join, axis=1)
    else:
        grp = pd.Series(["all"] * n, index=out.index)
    groups: dict[str, list[int]] = {}
    for i, k in enumerate(grp.tolist()):
        groups.setdefault(k, []).append(i)

    num = out[numeric_cols].apply(pd.to_numeric, errors="coerce") if numeric_cols else None
    if num is not None and not num.empty:
        values = num.to_numpy(dtype=float)
        m = values.shape[1]
        required = min(3, m)
        for _, idxs in groups.items():
            g = len(idxs)
            if g < 2:
                continue
            # Chunked vectorized comparison: avoids Python pair loops that freeze the UI
            # when many rows share the same key fields (e.g. missing timestamps).
            grp_values = values[idxs]
            block = 128
            for start in range(0, g, block):
                end = min(start + block, g)
                a = grp_values[start:end]
                b = grp_values
                present_both = np.isfinite(a)[:, None, :] & np.isfinite(b)[None, :, :]
                absdiff = np.abs(a[:, None, :] - b[None, :, :])
                denom = np.abs(b)[None, :, :]
                safe_denom = np.where(denom > 0, denom, 1.0)
                close = np.where(denom > 0, absdiff / safe_denom <= rel_tol, absdiff <= 1e-9)
                close = np.where(present_both, close, True)
                valid = (
                    close.all(axis=2)
                    & (present_both.sum(axis=2) >= required)
                    & np.any((absdiff > 1e-12) & present_both, axis=2)
                )
                for k, pos in enumerate(range(start, end)):
                    row = valid[k].copy()
                    row[pos] = False
                    candidates = np.flatnonzero(row)
                    if not candidates.size:
                        continue
                    i = idxs[pos]
                    j = idxs[int(candidates[0])]
                    if not is_near[i]:
                        is_near[i] = True
                        is_near[j] = True
                        near_of[i] = ids[j]
                        if near_of[j] is None:
                            near_of[j] = ids[i]

    out["is_near_duplicate"] = is_near
    out["near_dup_of"] = near_of
    return out


class LSHFingerprinter:
    """Simple random-hyperplane LSH for near-duplicate detection.

    This is a lightweight prototype implementation. It projects standardized
    numeric vectors onto random hyperplanes and uses bucket collisions as
    candidates, then verifies with Euclidean distance.
    """

    def __init__(self, num_planes: int | None = None, seed: int | None = None):
        self.num_planes = num_planes or settings.lsh_num_planes
        self.seed = seed if seed is not None else settings.seed
        self.planes: np.ndarray | None = None
        self.feature_means: np.ndarray | None = None
        self.feature_stds: np.ndarray | None = None
        self.feature_cols: list[str] = []

    def _prepare_matrix(self, df: pd.DataFrame, feature_cols: list[str], fit: bool) -> np.ndarray:
        X = df[feature_cols].apply(pd.to_numeric, errors="coerce").copy()
        # fill missing with column median (fit) or stored means
        if fit:
            self.feature_means = X.median(numeric_only=True).fillna(0.0).to_numpy(dtype=float)
            self.feature_stds = X.std(numeric_only=True).replace(0, 1).fillna(1.0).to_numpy(dtype=float)
        assert self.feature_means is not None and self.feature_stds is not None
        X = X.fillna(pd.Series(self.feature_means, index=feature_cols))
        Z = (X.to_numpy(dtype=float) - self.feature_means) / self.feature_stds
        return Z

    def fit(self, df: pd.DataFrame, feature_cols: list[str]) -> "LSHFingerprinter":
        self.feature_cols = list(feature_cols)
        Z = self._prepare_matrix(df, self.feature_cols, fit=True)
        rng = np.random.default_rng(self.seed)
        # planes: (n_features, num_planes)
        self.planes = rng.normal(size=(Z.shape[1], self.num_planes))
        return self

    def buckets(self, df: pd.DataFrame) -> pd.Series:
        if self.planes is None:
            raise ValueError("LSHFingerprinter not fit")
        Z = self._prepare_matrix(df, self.feature_cols, fit=False)
        proj = Z @ self.planes  # (n, num_planes)
        bits = (proj >= 0).astype(int)
        # pack bits to string bucket key
        keys = ["".join(map(str, row)) for row in bits]
        return pd.Series(keys, index=df.index, name="lsh_bucket")

    def flag_near_duplicates(self, df: pd.DataFrame, feature_cols: list[str], eps: float | None = None) -> pd.DataFrame:
        """Flag near-duplicate rows using LSH candidates + distance verification.

        Returns df with lsh_bucket, is_near_duplicate, near_dup_of columns.
        A row is near-duplicate if it shares a bucket with another row and
        their standardized Euclidean distance is <= eps.
        """
        eps = settings.lsh_distance_eps if eps is None else eps
        out = df.copy()
        if not self.feature_cols:
            self.fit(out, feature_cols)
        out["lsh_bucket"] = self.buckets(out)
        Z = self._prepare_matrix(out, self.feature_cols, fit=False)

        is_near = np.zeros(len(out), dtype=bool)
        near_of: list[str | None] = [None] * len(out)
        record_ids = out["record_id"].astype(str).tolist() if "record_id" in out.columns else [str(i) for i in out.index]

        # group by bucket
        bucket_to_indices: dict[str, list[int]] = {}
        for i, b in enumerate(out["lsh_bucket"].tolist()):
            bucket_to_indices.setdefault(b, []).append(i)

        for _, idxs in bucket_to_indices.items():
            if len(idxs) < 2:
                continue
            # Safety cap: degenerate buckets (e.g. many identical/empty rows) can make
            # all-pairs O(n^2) and freeze the UI. Large buckets fall back to NN check below.
            if len(idxs) > 250:
                continue
            # compare pairs within bucket
            for a_pos in range(len(idxs)):
                i = idxs[a_pos]
                for b_pos in range(a_pos + 1, len(idxs)):
                    j = idxs[b_pos]
                    dist = float(np.linalg.norm(Z[i] - Z[j]))
                    if dist <= eps:
                        is_near[i] = True
                        is_near[j] = True
                        if near_of[i] is None:
                            near_of[i] = record_ids[j]
                        if near_of[j] is None:
                            near_of[j] = record_ids[i]

        # Fallback: nearest-neighbor near-dup check (catches misses from bucket collisions).
        # Chunked matrix math avoids Python row loops that can freeze the UI on larger uploads.
        n = len(out)
        if n <= 5000:
            Zf = Z.astype(np.float32, copy=False)
            norms = (Zf * Zf).sum(axis=1)
            chunk = 128
            eps2 = float(eps) * float(eps)
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                block = Zf[start:end]
                # squared distances: ||a-b||^2 = ||a||^2 + ||b||^2 - 2a.b
                d2 = norms[start:end, None] + norms[None, :] - 2.0 * (block @ Zf.T)
                np.maximum(d2, 0.0, out=d2)
                for k, i in enumerate(range(start, end)):
                    d2[k, i] = np.inf
                nn_idx = np.argmin(d2, axis=1)
                nn_dist2 = d2[np.arange(end - start), nn_idx]
                hits = np.where(nn_dist2 <= eps2)[0]
                for k in hits:
                    i = start + int(k)
                    j = int(nn_idx[k])
                    is_near[i] = True
                    is_near[j] = True
                    if near_of[i] is None:
                        near_of[i] = record_ids[j]
                    if near_of[j] is None:
                        near_of[j] = record_ids[i]
        out["is_near_duplicate"] = is_near
        out["near_dup_of"] = near_of
        # don't mark exact duplicates as "near" only; keep both signals
        return out
