# Architecture — HealthData Poisoning Detector

## 1. Style
Modular **three-layer** architecture (per report Fig. 5.1), single Python process, fully local.

| Layer | Responsibility | Tech |
|-------|---------------|------|
| Presentation | Upload, mapping, scan trigger, review, override, export | Streamlit |
| Application & Detection | Ingest, normalize, features, 3 detectors, ensemble, explanations | Pandas, NumPy, scikit-learn, PyTorch |
| Data & Persistence | Staging, clean, quarantine, audit tables | SQLite (PostgreSQL optional later) |

## 2. Tech Stack
| Concern | Choice | Notes |
|---------|--------|-------|
| Language | Python 3.10+ | |
| Data | pandas, numpy | |
| ML | scikit-learn (IsolationForest, StandardScaler, NearestNeighbors) | |
| Deep model | PyTorch (small MLP autoencoder) | CPU is enough for the prototype; GPU optional |
| UI | Streamlit + Plotly | |
| DB | SQLite via SQLAlchemy | Same schema works on PostgreSQL |
| Validation | pydantic v2 for config and schema-map models | |
| Testing | pytest | One test per TC01–TC08 |
| Tooling | ruff, black, python-dotenv, joblib | |

## 3. End-to-End App Flow
```
 Raw CSV ─► [1 Ingest & Normalize] ─► [2 Feature Extraction] ─► [3 Detection Engine] ─► [4 Route & Explain]
                 │                          │                         │                       │
        schema map, units,          time deltas, ratios,       IsolationForest, AE,      Clean Store  ◄─ override ─┐
        ISO timestamps,             LSH / exact hashes         ClinicalRuleEngine        Quarantine Queue ─────────┘
        missing flags                                          → R(x) = αS_IF+βS_AE+γS_rule     │
                                                                                         Streamlit dashboard
                                                                                         + Audit log + Clean export
```

### User flow (Streamlit pages)
1. **Upload** → file validated (TC01 / TC08). Error banner on failure.
2. **Schema Map** → map columns to canonical fields, pick units and timestamp formats.
3. **Scan** → progress bar. Pipeline runs and results are persisted.
4. **Overview** → integrity %, flagged count, score histogram, reason-tag breakdown.
5. **Quarantine Review** *(admin)* → filter/sort rows, view tags and per-feature contribution, override to Clean (TC06).
6. **Export** → clean CSV with zero quarantined rows (TC07).
7. **Evaluation** → synthetic-injection benchmark (Recall, FPR, throughput).
8. **Audit Log** *(admin)* → overrides, exports, threshold changes.

### Sequence (scan)
`Analyst → UI.upload → DatasetIngestor.load → normalize → FeatureExtractor.build → PoisoningDetector.score(IF, AE, Rules) → Router.partition(τ) → AuditRepository.save → UI.render`

## 4. Canonical Data Schema
Required after mapping (names are canonical; source columns are mapped by the user):

| Field | Type | Notes |
|-------|------|-------|
| `record_id` | str | Generated if absent |
| `patient_id` | str | Used for duplicate trajectories |
| `age` | float | years |
| `sex` | cat | optional |
| `hr`, `sbp`, `dbp`, `temp_c`, `spo2`, `rr` | float | vitals |
| `admit_ts`, `diag_ts`, `med_ts`, `discharge_ts` | datetime (ISO) | Any may be missing; rules skip missing |
| `diagnosis_code` | cat | optional |
| `site_id` | str | optional, multi-site trials |

Derived features: `bp_age_ratio`, `hr_temp_ratio`, `shock_index = hr/sbp`, `pulse_pressure = sbp-dbp`, `los_hours`, `admit_to_diag_h`, `diag_to_med_h`, `row_hash`, `lsh_bucket`.

## 5. Database Tables (SQLite)
```
staging(record_id PK, batch_id, <canonical cols>, <derived cols>)
scores(record_id PK, batch_id, s_if, s_ae, s_rule, risk, flagged, tags_json)
clean_store(record_id PK, batch_id, <canonical cols>, source ENUM('auto','override'))
quarantine(record_id PK, batch_id, risk, tags_json, status ENUM('pending','overridden','confirmed'))
audit_log(id PK, ts, actor_role, action, batch_id, record_id NULL, detail_json)
batches(batch_id PK, filename, rows, created_at, tau, weights_json, model_version)
```

## 6. Folder & File Structure
```
healthdata-poisoning-detector/
├── README.md
├── pyproject.toml            # or requirements.txt
├── .env.example
├── .streamlit/
│   └── config.toml           # theme (see design.md)
├── app/
│   ├── main.py               # Streamlit entry, page router, role switch
│   ├── pages/
│   │   ├── 1_Upload.py
│   │   ├── 2_Schema_Map.py
│   │   ├── 3_Scan.py
│   │   ├── 4_Overview.py
│   │   ├── 5_Quarantine_Review.py
│   │   ├── 6_Export.py
│   │   ├── 7_Evaluation.py
│   │   └── 8_Audit_Log.py
│   ├── components/           # reusable UI: score_badge.py, tag_chip.py, metric_card.py, charts.py
│   └── state.py              # st.session_state helpers
├── core/
│   ├── config.py             # pydantic Settings (weights, tau, paths, seeds)
│   ├── schema.py             # canonical schema + SchemaMap model
│   ├── ingestion.py          # DatasetIngestor: load, validate, normalize
│   ├── features.py           # FeatureExtractor: deltas, ratios, shock index
│   ├── fingerprint.py        # exact hash + random-hyperplane LSH near-dup
│   ├── detectors/
│   │   ├── isolation.py      # IF wrapper → S_IF in [0,1]
│   │   ├── autoencoder.py    # PyTorch AE, train/score → S_AE
│   │   └── rules.py          # ClinicalRuleEngine → S_rule + tags
│   ├── ensemble.py           # PoisoningDetector: fuse, threshold, hard override
│   ├── explain.py            # reason tags + per-feature contributions
│   ├── router.py             # partition into clean / quarantine
│   ├── calibration.py        # τ* cost minimization, P99 baseline
│   └── errors.py             # custom exceptions
├── data_layer/
│   ├── db.py                 # engine/session
│   ├── models.py             # SQLAlchemy tables
│   └── repository.py         # AuditRepository, QuarantineRepository
├── simulation/
│   ├── generate_clean.py     # synthetic EHR generator
│   └── inject_poison.py      # duplicates, inverted ts, out-of-range, subtle multivariate
├── models/                   # saved artifacts (joblib, .pt) — gitignored
├── data/
│   ├── sample/               # small demo CSVs (synthetic only)
│   └── runtime/              # SQLite file, exports — gitignored
├── tests/
│   ├── test_tc01_ingest.py … test_tc08_malformed.py
│   ├── test_rules.py, test_ensemble.py, test_fingerprint.py
│   └── conftest.py
├── docs/                     # PRD.md, Architecture.md, rules.md, phases.md, design.md, memory.md
└── scripts/
    ├── train_baseline.py     # fit IF + AE on clean reference
    └── run_benchmark.py      # 1/5/10% injection, 10k/50k/100k throughput
```

## 7. Class Design (report Fig. 5.3)
- `DatasetIngestor` — `load(file) -> DataFrame`, `apply_schema_map()`, `normalize()`
- `FeatureExtractor` — `build(df) -> FeatureFrame`
- `ClinicalRuleEngine` — `evaluate(row) -> (score, tags)`
- `PoisoningDetector` — `fit(clean_df)`, `score(df) -> DataFrame[s_if, s_ae, s_rule, risk]`
- `Router` — `partition(scores, tau) -> (clean, quarantine)`
- `AuditRepository` — `log(action, ...)`, `list()`

## 8. Key Design Decisions
1. **Semi-supervised, one-class training.** IF and AE are fit on clean baseline data only.
2. **Hard rules override ML.** `S_rule = 1.0` always flags, whatever R(x) is.
3. **Everything explainable.** The scoring function returns tags, not just scalars.
4. **Local-only.** No outbound network calls from `core/` or `data_layer/`.
5. **Deterministic.** Fixed seeds, versioned model artifacts, config stored per batch.
