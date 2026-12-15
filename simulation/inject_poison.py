"""Inject synthetic poisoning attacks into a clean EHR dataframe.

Attack types:
1. exact duplicate
2. near-duplicate (±2% jitter on numeric vitals)
3. inverted timestamps
4. out-of-range vitals
5. subtle multivariate poison (individually plausible, implausible combination)

Returns poisoned dataframe and a ground-truth labels dataframe (kept separate).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


ATTACK_TYPES = ["exact_duplicate", "near_duplicate", "inverted_timestamp", "out_of_range", "multivariate"]


def inject_poison(df: pd.DataFrame, rate: float = 0.05, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < rate < 1:
        raise ValueError("rate must be between 0 and 1")
    rng = np.random.default_rng(seed)
    n = len(df)
    k = max(1, int(round(n * rate)))
    # choose source rows to poison (for non-duplicate attacks we modify copies; for duplicates we append)
    base = df.copy().reset_index(drop=True)
    # mark originals as clean
    truth_rows = [{"record_id": rid, "is_poison": 0, "attack_type": "clean"} for rid in base["record_id"].astype(str)]

    poisoned_rows = []
    attack_choices = rng.choice(ATTACK_TYPES, size=k, replace=True)

    for i, attack in enumerate(attack_choices):
        src = base.iloc[int(rng.integers(0, len(base)))].copy()
        new_id = f"poison_{attack[:3]}_{i+1:05d}"
        src["record_id"] = new_id

        if attack == "exact_duplicate":
            # exact copy of an existing row (including its values) but new record_id? 
            # For detection we want same canonical hash: keep values same, but record_id is not in hash by default.
            donor = base.iloc[int(rng.integers(0, len(base)))].copy()
            src = donor.copy()
            src["record_id"] = new_id
            # keep all other values identical

        elif attack == "near_duplicate":
            donor = base.iloc[int(rng.integers(0, len(base)))].copy()
            src = donor.copy()
            src["record_id"] = new_id
            for col in ["hr", "sbp", "dbp", "temp_c", "spo2", "rr", "age"]:
                if col in src.index and pd.notna(src[col]):
                    val = float(src[col])
                    jitter = val * float(rng.uniform(-0.02, 0.02))
                    src[col] = round(val + jitter, 2)

        elif attack == "inverted_timestamp":
            # swap admit/discharge
            admit = src.get("admit_ts")
            discharge = src.get("discharge_ts")
            if pd.isna(admit) or pd.isna(discharge):
                # force an inverted pair
                admit = pd.Timestamp("2025-06-10 10:00:00")
                discharge = pd.Timestamp("2025-06-09 08:00:00")
            src["admit_ts"] = str(discharge)
            src["discharge_ts"] = str(admit)
            # also make med after discharge sometimes
            if rng.random() < 0.5:
                src["med_ts"] = str(pd.to_datetime(src["discharge_ts"]) + pd.Timedelta(hours=5))

        elif attack == "out_of_range":
            choice = rng.choice(["hr", "temp_c", "spo2", "bp", "age"])
            if choice == "hr":
                src["hr"] = float(rng.choice([0, 999, 450, -20]))
            elif choice == "temp_c":
                src["temp_c"] = float(rng.choice([15.0, 60.0, 0.0]))
            elif choice == "spo2":
                src["spo2"] = float(rng.choice([5, 150, 999]))
            elif choice == "bp":
                # impossible sbp <= dbp or extreme
                if rng.random() < 0.5:
                    src["sbp"] = 80
                    src["dbp"] = 120
                else:
                    src["sbp"] = 400
                    src["dbp"] = 5
            elif choice == "age":
                src["age"] = int(rng.choice([-5, 200, 999]))

        elif attack == "multivariate":
            # individually plausible but combination is suspicious:
            # very low sbp with very high hr (shock-like) but normal temp/spo2 and discharged quickly
            src["age"] = int(rng.integers(25, 45))
            src["sbp"] = float(rng.uniform(85, 95))      # plausible low-normal
            src["dbp"] = float(rng.uniform(55, 65))
            src["hr"] = float(rng.uniform(135, 160))     # plausible high
            src["temp_c"] = float(rng.uniform(36.5, 37.2))  # normal
            src["spo2"] = float(rng.uniform(96, 99))     # normal
            src["rr"] = float(rng.uniform(14, 18))       # normal
            # short LOS to amplify S2 / implausible combination
            admit = pd.Timestamp("2025-07-01 08:00:00")
            src["admit_ts"] = str(admit)
            src["diag_ts"] = str(admit + pd.Timedelta(hours=1))
            src["med_ts"] = str(admit + pd.Timedelta(hours=2))
            src["discharge_ts"] = str(admit + pd.Timedelta(hours=2, minutes=30))

        poisoned_rows.append(src.to_dict())
        truth_rows.append({"record_id": new_id, "is_poison": 1, "attack_type": attack})

    poisoned_df = pd.concat([base, pd.DataFrame(poisoned_rows)], ignore_index=True)
    # shuffle so poisons aren't all at end
    poisoned_df = poisoned_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    truth_df = pd.DataFrame(truth_rows)
    return poisoned_df, truth_df


def summarize_ground_truth(truth_df: pd.DataFrame) -> dict:
    total = len(truth_df)
    poison = truth_df[truth_df["is_poison"] == 1]
    return {
        "total_rows": total,
        "poison_rows": int(len(poison)),
        "clean_rows": int(total - len(poison)),
        "rate": float(len(poison) / total) if total else 0.0,
        "by_type": poison["attack_type"].value_counts().to_dict(),
    }


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth-out", required=True)
    ap.add_argument("--rate", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    df = pd.read_csv(args.inp)
    poisoned, truth = inject_poison(df, rate=args.rate, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    poisoned.to_csv(args.out, index=False)
    truth.to_csv(args.truth_out, index=False)
    print(summarize_ground_truth(truth))
