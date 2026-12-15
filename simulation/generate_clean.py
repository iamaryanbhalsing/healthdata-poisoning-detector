"""Generate synthetic clean EHR-like tabular data.

The data is synthetic and contains no real patient information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_clean_ehr(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    patient_ids = [f"P{100000 + i}" for i in range(max(200, n // 3))]
    rows = []
    base_date = pd.Timestamp("2025-01-01")
    for i in range(n):
        patient_id = rng.choice(patient_ids)
        age = int(np.clip(rng.normal(52, 18), 1, 95))
        sex = rng.choice(["M", "F"])
        # correlated vitals with age influence
        sbp = float(np.clip(rng.normal(118 + 0.35 * (age - 40), 12), 90, 185))
        dbp = float(np.clip(rng.normal(72 + 0.12 * (age - 40), 8), 55, min(sbp - 10, 110)))
        hr = float(np.clip(rng.normal(78 + rng.normal(0, 6), 10), 50, 125))
        temp_c = float(np.clip(rng.normal(36.8, 0.35), 35.8, 38.6))
        spo2 = float(np.clip(rng.normal(97.2, 1.4), 92, 100))
        rr = float(np.clip(rng.normal(16, 2.5), 10, 28))

        admit = base_date + pd.to_timedelta(int(rng.integers(0, 365)), unit="D") + pd.to_timedelta(int(rng.integers(0, 24)), unit="h")
        diag_offset_h = int(rng.integers(0, 6))
        med_offset_h = int(rng.integers(diag_offset_h, diag_offset_h + 8))
        los_h = int(np.clip(rng.normal(72, 30), 6, 240))
        diag = admit + pd.to_timedelta(diag_offset_h, unit="h")
        med = admit + pd.to_timedelta(med_offset_h, unit="h")
        discharge = admit + pd.to_timedelta(los_h, unit="h")
        diagnosis_code = rng.choice(["I10", "E11", "J18", "N39.0", "K21.9", "I25.10", "J45.909", "M54.5"])

        rows.append({
            "record_id": f"rec_{i+1:06d}",
            "patient_id": patient_id,
            "age": age,
            "sex": sex,
            "hr": round(hr, 1),
            "sbp": round(sbp, 1),
            "dbp": round(dbp, 1),
            "temp_c": round(temp_c, 2),
            "spo2": round(spo2, 1),
            "rr": round(rr, 1),
            "admit_ts": admit.isoformat(sep=" "),
            "diag_ts": diag.isoformat(sep=" "),
            "med_ts": med.isoformat(sep=" "),
            "discharge_ts": discharge.isoformat(sep=" "),
            "diagnosis_code": diagnosis_code,
            "site_id": rng.choice(["SITE_A", "SITE_B", "SITE_C"]),
        })

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="data/sample/clean_10k.csv")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_clean_ehr(n=args.n, seed=args.seed)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")
