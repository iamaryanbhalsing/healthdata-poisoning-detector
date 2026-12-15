import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.generate_clean import generate_clean_ehr
from simulation.inject_poison import inject_poison
from core.features import build_features
from core.fingerprint import flag_exact_duplicates, flag_near_duplicates_by_jitter, LSHFingerprinter
from core.features import FEATURE_COLUMNS_FOR_MODEL


def test_tc02_exact_and_near_duplicates():
    clean = generate_clean_ehr(n=300, seed=42)
    poisoned, truth = inject_poison(clean, rate=0.2, seed=42)
    feats = build_features(poisoned)
    feats = flag_exact_duplicates(feats)

    merged = feats.merge(truth, on="record_id", how="left")
    exact = merged[merged["attack_type"] == "exact_duplicate"]
    assert len(exact) > 0
    # exact duplicate rows should be flagged as exact duplicates
    catch = exact["is_exact_duplicate"].mean()
    assert catch == 1.0

    # near duplicates
    lsh = LSHFingerprinter()
    lsh.fit(feats, [c for c in FEATURE_COLUMNS_FOR_MODEL if c in feats.columns])
    feats2 = lsh.flag_near_duplicates(feats, [c for c in FEATURE_COLUMNS_FOR_MODEL if c in feats.columns])
    feats2 = flag_near_duplicates_by_jitter(feats2)
    merged2 = feats2.merge(truth, on="record_id", how="left")
    near = merged2[merged2["attack_type"] == "near_duplicate"]
    assert len(near) > 0
    near_catch = near["is_near_duplicate"].mean()
    # prototype target: >= 0.90
    assert near_catch >= 0.9
