import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.generate_clean import generate_clean_ehr
from simulation.inject_poison import inject_poison
from core.scoring import fit_baseline, score_dataset
from core.config import settings


def test_tc05_multivariate_poison_flagged():
    clean = generate_clean_ehr(n=600, seed=settings.seed)
    artifacts = fit_baseline(clean)
    poisoned, truth = inject_poison(clean, rate=0.10, seed=settings.seed)
    scored = score_dataset(poisoned, artifacts, tau=settings.tau)
    merged = scored.merge(truth, on="record_id", how="left")
    mult = merged[merged["attack_type"] == "multivariate"]
    assert len(mult) > 0
    # Prototype expectation: multivariate attacks should be mostly caught by ensemble/rules.
    catch = float(mult["flagged"].mean())
    assert catch >= 0.8
