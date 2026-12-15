"""Train baseline IF + AE models on synthetic clean data."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import settings
from core.scoring import fit_baseline, save_artifacts
from simulation.generate_clean import generate_clean_ehr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=settings.seed)
    ap.add_argument("--out-dir", type=str, default=str(settings.models_dir))
    args = ap.parse_args()

    settings.ensure_dirs()
    clean = generate_clean_ehr(n=args.n, seed=args.seed)
    artifacts = fit_baseline(clean)
    save_artifacts(artifacts, models_dir=Path(args.out_dir))
    print(f"Saved baseline artifacts to {args.out_dir} (trained on {len(clean)} clean rows).")


if __name__ == "__main__":
    main()
