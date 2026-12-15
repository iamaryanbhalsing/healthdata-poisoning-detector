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

    num = out[numeric_cols].apply(pd.to_numeric, errors="coerce") if numeric_cols else pd.DataFrame(index=out.index)
    for _, idxs in groups.items():
        if len(idxs) < 2:
            continue
        for a in range(len(idxs)):
            i = idxs[a]
            for b in range(a + 1, len(idxs)):
                j = idxs[b]
                if numeric_cols:
                    vi = num.iloc[i]
                    vj = num.iloc[j]
                    # require both present for at least some fields and all present close
                    present = vi.notna() & vj.notna()
                    if present.sum() < min(3, len(numeric_cols)):
                        continue
                    # relative difference; avoid divide by zero
                    denom = vj.abs().replace(0, np.nan)
                    rel = ((vi - vj).abs() / denom)
                    # for zeros, use absolute tolerance
                    zero_mask = denom.isna() & present
                    ok = rel[present & ~zero_mask].le(rel_tol).all() if (present & ~zero_mask).any() else True
                    ok = ok and ((vi[zero_mask] - vj[zero_mask]).abs().le(1e-9).all() if zero_mask.any() else True)
                    # also ensure at least one value actually differs or very close (to catch jitter copies)
                    if not ok:
                        continue
                    # don't mark exact-identical rows here (exact hash handles that)
                    if (vi[present] == vj[present]).all():
                        continue
                else:
                    continue
                is_near[i] = True
                is_near[j] = True
                if near_of[i] is None:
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

        # Fallback: for small/medium batches, also catch nearest-neighbor near-dups
        # missed by bucket collisions (prototype safety net).
        n = len(out)
        if n <= 5000:
            # brute-force nearest neighbor in standardized space
            # (O(n^2) but fine for prototype/demo sizes)
            for i in range(n):
                dists = np.linalg.norm(Z - Z[i], axis=1)
                dists[i] = np.inf
                j = int(np.argmin(dists))
                if float(dists[j]) <= eps:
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
