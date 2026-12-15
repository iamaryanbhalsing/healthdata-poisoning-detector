"""Run synthetic benchmark and write results JSON."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import settings
from core.scoring import fit_baseline, score_dataset
from simulation.generate_clean import generate_clean_ehr
from simulation.inject_poison import inject_poison


def run(n_rows: int, rate: float, tau: float, seed: int) -> dict:
    clean_ref = generate_clean_ehr(n=max(n_rows, 2000), seed=seed)
    artifacts = fit_baseline(clean_ref)
    clean = generate_clean_ehr(n=n_rows, seed=seed + 10)
    poisoned, truth = inject_poison(clean, rate=rate, seed=seed + 100)

    t0 = time.perf_counter()
    scored = score_dataset(poisoned, artifacts, tau=tau)
    elapsed = time.perf_counter() - t0
    merged = scored.merge(truth, on="record_id", how="left")
    merged["is_poison"] = merged["is_poison"].fillna(0).astype(int)
    y_true = merged["is_poison"].to_numpy()
    y_pred = merged["flagged"].astype(int).to_numpy()
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    def catch(attack: str) -> float:
        sub = merged[merged["attack_type"] == attack]
        return float(sub["flagged"].mean()) if len(sub) else 0.0

    return {
        "rows": len(merged),
        "injection_rate": rate,
        "recall": round(recall, 4),
        "fpr": round(fpr, 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "exact_duplicate_catch": round(catch("exact_duplicate"), 4),
        "near_duplicate_catch": round(catch("near_duplicate"), 4),
        "inverted_timestamp_catch": round(catch("inverted_timestamp"), 4),
        "out_of_range_catch": round(catch("out_of_range"), 4),
        "multivariate_catch": round(catch("multivariate"), 4),
        "throughput_rows_per_sec": round(len(merged) / elapsed, 2),
        "elapsed_sec": round(elapsed, 3),
        "tau": tau,
        "seed": seed,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[2000])
    ap.add_argument("--rates", type=float, nargs="+", default=[0.01, 0.05, 0.10])
    ap.add_argument("--tau", type=float, default=settings.tau)
    ap.add_argument("--seed", type=int, default=settings.seed)
    ap.add_argument("--out", type=str, default="data/runtime/benchmark_results.json")
    args = ap.parse_args()

    settings.ensure_dirs()
    results = []
    for n in args.rows:
        for rate in args.rates:
            print(f"Running n={n} rate={rate}...")
            results.append(run(n, rate, args.tau, args.seed))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
