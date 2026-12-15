# phases.md — Build Plan

Build in order. Don't start a phase until the previous phase's **Done when** is met. Each phase ends with working, tested software.

Suggested split for the 4-person team is in brackets; adjust as needed. Time estimates assume part-time student work.

---

## Phase 0 — Setup (½ day)
- Create repo with the folder structure from `Architecture.md`.
- `requirements.txt`, virtualenv, ruff/black, pytest, `.gitignore`, `.env.example`.
- `core/config.py` with pydantic settings (weights, τ, seed, paths).
- Streamlit "hello" page with theme from `design.md`.

**Done when:** `streamlit run app/main.py` opens a themed empty shell and `pytest` runs (0 tests OK).

---

## Phase 1 — Synthetic Data & Poison Injector (2 days) [Narendra]
- `simulation/generate_clean.py`: N-row synthetic EHR with realistic correlated vitals (age-dependent BP, HR vs temp), ordered timestamps, a few repeat-visit patients.
- `simulation/inject_poison.py` with five attack types:
  1. exact duplicates, 2. near-duplicates (±2% jitter), 3. inverted timestamps, 4. out-of-range vitals, 5. subtle multivariate poison (individually plausible values, implausible combination).
- Injection rates 1 / 5 / 10%; output includes a hidden ground-truth column in a separate file.
- Save `data/sample/clean_10k.csv` and `poisoned_5pct.csv`.

**Done when:** generator is seed-reproducible and the injected counts match requested rates.

---

## Phase 2 — Ingestion & Normalization (2 days) [Aryan]
- `schema.py`, `ingestion.py`: CSV load, size/encoding checks, schema map, unit conversion (°F→°C), ISO timestamps, missing flags.
- `errors.py`; graceful failures.
- `data_layer/` tables and repositories (staging, batches).
- Streamlit pages 1 (Upload) and 2 (Schema Map).

**Done when:** TC01 and TC08 pass. A bad file shows a banner, and a good file lands in `staging`.

---

## Phase 3 — Feature Extraction & Fingerprinting (2 days) [Amit]
- `features.py`: time deltas, `bp_age_ratio`, `hr_temp_ratio`, `shock_index`, `pulse_pressure`.
- `fingerprint.py`: exact SHA-256 hash and random-hyperplane LSH with distance verification.

**Done when:** TC02 detection logic passes in unit tests: exact copies 100%, ±2% jitter copies ≥ 90% on the synthetic set.

---

## Phase 4 — Clinical Rule Engine (1–2 days) [Mahendra]
- `detectors/rules.py` implementing hard and soft rules from `rules.md` as vectorized masks.
- Tag generation and `S_rule`.

**Done when:** TC03 and TC04 pass, with 100% catch of inverted timestamps and out-of-range vitals in the synthetic set. Rule thresholds are reviewed by the guide.

---

## Phase 5 — ML Detectors (3 days) [Aryan + Amit]
- `detectors/isolation.py`: fit on clean reference, map to S_IF in [0,1].
- `detectors/autoencoder.py`: PyTorch AE, early stopping, P99 baseline, S_AE.
- `scripts/train_baseline.py` saves artifacts to `models/` with metadata (version, seed, feature list).

**Done when:** on `poisoned_5pct.csv`, each detector alone beats a random baseline and the AE catches the subtle multivariate attack more often than IF does (record the numbers in `memory.md`, whatever they are).

---

## Phase 6 — Ensemble, Calibration, Routing (2 days) [Aryan]
- `ensemble.py`: `R = αS_IF + βS_AE + γS_rule`, hard override, thresholding.
- `calibration.py`: τ* by cost minimization (C_FN : C_FP = 5 : 1 default).
- `router.py` + persistence into `scores`, `clean_store`, `quarantine`.
- `explain.py`: reason tags (rule tags + "Unusual combination of features: X, Y" from per-feature AE error + top IF features).

**Done when:** TC05 passes; every flagged row has ≥1 tag; every input row lands in exactly one bucket.

---

## Phase 7 — Dashboard (3 days) [Narendra + Mahendra]
- Pages 3–6, 8: Scan (progress), Overview (integrity %, histogram, tag breakdown), Quarantine Review (filter/sort, row detail with feature contributions, override), Export, Audit Log.
- Role switch (Analyst / Admin) gating threshold change and override.
- Disclaimer banner.

**Done when:** TC06 and TC07 pass through the UI. An override moves the row to Clean and writes an audit entry. The export contains zero quarantined rows.

---

## Phase 8 — Evaluation & Benchmarks (2 days) [Amit + Mahendra]
- `scripts/run_benchmark.py`: Recall and FPR at 1/5/10% injection, duplicate and temporal catch rates, throughput at 10k/50k/100k rows.
- Page 7 (Evaluation) shows the stored results, with plots.
- Ablation: IF only vs AE only vs rules only vs ensemble.

**Done when:** a results table (Report Table 6.1 format) is generated from recorded runs. Nothing is typed by hand.

---

## Phase 9 — Hardening & Docs (2 days) [All]
- Full pytest suite green (TC01–TC08 + unit tests).
- Offline check, upload size limit, CSV-injection guard.
- README with install, run, demo script (5-minute walkthrough).
- Final UI polish against `design.md`.
- Update the report's Table D.1 statuses from "Pending" to the actual results, with evidence.

**Done when:** a fresh clone, `pip install -r requirements.txt`, and the demo script work end to end on a clean machine.

---

## Stretch (only after Phase 9)
- PostgreSQL option, SHAP-style attributions, public de-identified dataset validation (e.g., MIMIC-IV, if access is approved), HL7/FHIR file import.

## Dependency Order
`0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9` (Phases 3 and 4 can run in parallel after Phase 2. Phase 7 UI work can start once Phase 6 produces stored scores.)

## Rule for AI-assisted building
Work one phase at a time. Start each session by reading `memory.md`, do only the current phase's tasks, run its tests, then update `memory.md` before stopping.
