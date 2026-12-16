# HealthData Poisoning Detector (HDPD)

> **Research prototype. Not a medical device. Flags require human review.**

A local-first pre-processing firewall for tabular medical data. It sits between raw EHR/vital-sign CSVs and downstream AI training or analytics, assigns every record a poisoning risk score `R(x) ∈ [0, 1]`, routes suspicious rows to a **Quarantine Queue** with human-readable reason tags, and exports only verified clean data.

| | |
|---|---|
| **Project** | SY B.Tech Computer Engineering Minor Project (design phase Sem III, 2026–27; prototype = implementation phase) |
| **Institute** | MIT Academy of Engineering, Alandi (D), Pune |
| **Team** | Aryan Bhalsing · Amit Dangat · Narendra Lipane · Mahendra Sangade |
| **Guide** | Mr. Krunal B. Pawar Sir · **Coordinator:** Dr. Padma Nimbhore Mam · **HOD:** Dr. P. D. Ganjewar Sir |
| **SDGs** | 3 (primary), 9, 16 |
| **Repository** | https://github.com/iamaryanbhalsing/healthdata-poisoning-detector |
| **Status** | Prototype complete: all 10 tests pass, dashboard QA'd, benchmarks recorded on synthetic data |
| **Documentation** | https://drive.google.com/file/d/1-HP2FFE1zXCpg6WnrpCwDxtWhshYjhT3/view?usp=sharing |

---

## 1. Why it exists

- Ordinary ETL/schema checks validate types and nulls but miss **semantically impossible** records (discharge before admission, HR 450 bpm, contradictory vitals).
- Data poisoning at even 1–5% can degrade diagnostic models.
- Exact and near-duplicate records inflate statistics and can enable claim fraud.
- Black-box outlier filters give no explanation, so an admin cannot distinguish a rare real emergency from tampering.

**Goals achieved:** end-to-end ingest → features → score → route pipeline · temporal and out-of-range detection · multivariate anomaly detection with Isolation Forest + Autoencoder · explainable dashboard with row-level tags · measured synthetic benchmarks (Recall, FPR, catch rates, throughput).

---

## 2. What is implemented

- **Ingestion & normalization:** CSV validation, file-type/size checks (200 MB default), interactive schema mapping, °F→°C conversion, ISO timestamp parsing, missing/unparseable-value counting, graceful error banners.
- **Fingerprinting:** SHA-256 canonical-row hashes for exact duplicates + random-hyperplane LSH with distance verification and a ±3% jitter pass for near-duplicates.
- **Features:** time deltas (`los_hours`, `admit_to_diag_h`, `diag_to_med_h`), `bp_age_ratio`, `hr_temp_ratio`, `shock_index = hr/sbp`, `pulse_pressure`.
- **Clinical rule engine:** 10 hard impossibility rules + 4 soft plausibility rules, `S_rule = max(rule scores)`, one tag per fired rule.
- **ML detectors:** scikit-learn Isolation Forest and a small PyTorch MLP autoencoder (`d → 16 → 8 → 16 → d`), both trained only on a clean reference; NumPy/PCA + robust-zscore fallbacks when sklearn/torch are unavailable.
- **Ensemble & routing:** weighted score, hard-rule override, threshold τ, SQLite clean/quarantine/audit routing.
- **Explainability:** reason tags, top per-feature autoencoder reconstruction errors, detector component scores on every flagged row.
- **Dashboard:** 8 Streamlit pages with role switch (Analyst/Admin), shared-password gate, offline theme, disclaimer banner.
- **Evaluation:** synthetic generator + five poisoning attacks, CLI benchmark script, stored JSON results, Evaluation page with plots.
- **Security hardening:** parameterized SQL via SQLAlchemy, CSV-injection sanitization on export, no PHI in logs/sample data, no external network requests, no LLM in the detection path.

---

## 3. How it works

### 3.1 Pipeline

```text
Raw CSV ─► [1 Ingest & Normalize] ─► [2 Feature Extraction] ─► [3 Detection Engine] ─► [4 Route & Explain]
              schema map, units,       time deltas, ratios,     IsolationForest, AE,      Clean Store ◄─ override ─┐
              ISO timestamps,          LSH / exact hashes       Clinical rules                Quarantine ───────────┘
              missing flags                                     → R(x) = α·S_IF + β·S_AE + γ·S_rule
                                                                                            Dashboard + Audit log + Clean export
```

### 3.2 Scoring (report equations 4.1, 4.2, 5.1, 5.2)

```text
S_IF(x)   = 2^(-E[h(x)] / c(ψ))              # Isolation Forest, mapped to [0,1]
S_AE(x)   = min(1, MSE(x) / P99_clean)       # Autoencoder, P99 from clean reference
S_rule(x) ∈ [0,1]                            # max of fired clinical rules
R(x)      = 0.35·S_IF + 0.40·S_AE + 0.25·S_rule
flag if   R(x) ≥ τ  OR  S_rule = 1.0         # hard impossibility always flags
τ*        = argmin C_FN·FN(τ) + C_FP·FP(τ)   # C_FN:C_FP = 5:1 default
```

All three component scores are clipped to `[0, 1]`; the weights are validated to sum to 1. τ is adjustable in the Scan page (default 0.60).

### 3.3 Canonical schema

`record_id, patient_id, age, sex, hr, sbp, dbp, temp_c, spo2, rr, admit_ts, diag_ts, med_ts, discharge_ts, diagnosis_code, site_id`

Missing timestamps are allowed (rules skip them and add a tag); `record_id` is generated if absent and deduplicated if repeated.

### 3.4 Injected attacks (synthetic evaluation only)

1. Exact duplicates · 2. Near-duplicates (±2% numeric jitter) · 3. Inverted timestamps · 4. Out-of-range vitals · 5. Subtle multivariate poison (individually plausible values, implausible combination). Ground truth is written to a separate file; rates 1/5/10% are supported.

### 3.5 Clinical rules (configurable in `core/config.py`)

**Hard (`S_rule = 1.0`, always quarantine):** discharge before admission · event before admission · medication after discharge · HR outside 10–300 · SBP outside 30–300 or DBP outside 10–200 · `sbp ≤ dbp` · temperature outside 25–45 °C · SpO₂ outside 30–100 · age outside 0–120 · exact duplicate.

**Soft:** extreme-but-plausible vital (0.4) · high shock index with short stay (0.6) · verified near-duplicate (0.8) · implausible inter-event gap (0.5).

> These defaults are physiological plausibility limits, not diagnostic thresholds; guide sign-off is still pending.

### 3.6 Persistence

SQLite tables: `batches`, `staging`, `scores`, `clean_store`, `quarantine`, `audit_log`. Every input row ends in exactly one bucket: **Clean**, **Quarantine**, or **Rejected-at-ingest**. Every override and export is audited with role, time, batch and record ID — never full patient rows.

---

## 4. Architecture & code map

| Layer | Responsibility | Tech |
|---|---|---|
| Presentation | Upload, mapping, scan, review, override, export | Streamlit + Plotly |
| Application & detection | Ingest, normalize, features, 3 detectors, ensemble, explanations | pandas, numpy, scikit-learn, PyTorch |
| Data & persistence | Staging, clean, quarantine, batches, audit | SQLite via SQLAlchemy |

```text
app/                      Streamlit entry point, 8 pages, session state, auth gate, UI components
core/                     config, schema, ingestion, features, fingerprinting
core/detectors/           rules.py, isolation.py, autoencoder.py
core/ensemble.py          score fusion + hard override
core/calibration.py       τ* by cost minimization
core/explain.py           reason tags + per-feature AE deviations
core/router.py            clean/quarantine partition
data_layer/               db.py, models.py, repository.py
simulation/               generate_clean.py, inject_poison.py
scripts/                  train_baseline.py, run_demo.py, run_benchmark.py
tests/                    TC01–TC08 + upload-limit test
docs/                     PRD, Architecture, rules, phases, design, memory
data/sample/              synthetic demo CSVs (committed)
data/runtime/, models/    generated at runtime (gitignored)
```

Key design decisions: one-class training on clean reference only · hard rules override ML · deterministic seeds (`42`) · no business logic in pages · no outbound network calls from `core/` or `data_layer/`.

---

## 5. Run it

### 5.1 Hosted demo

Deployed with Streamlit Community Cloud from this repo (main file `app/main.py`). A shared password is required; configure it in **App settings → Secrets**:

```toml
[auth]
password = "choose-a-strong-password"
```

Local equivalents: `.streamlit/secrets.toml` (gitignored) or `HDPD_PASSWORD` environment variable. If neither is set, the app fails closed. Use **Sign out** in the sidebar to end a session.

### 5.2 Local, fastest demo (no extra packages beyond numpy/pandas)

```bash
python3 scripts/run_demo.py
```

Generates synthetic data, trains the baseline, scores records, and writes:
- `data/runtime/report.html`
- `data/runtime/demo_clean_export.csv`
- `data/runtime/demo_quarantine.csv`

### 5.3 Local, full dashboard

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/main.py
```

Five-minute walkthrough: **Upload** → generate demo dataset → **Schema Map** → apply mapping → **Scan** → train baseline (first time) → run scan → **Overview** → **Quarantine Review** (switch to Admin) → override a row → **Export** → **Evaluation**.

### 5.4 CLI scripts

```bash
python scripts/train_baseline.py --n 5000
python scripts/run_benchmark.py --rows 2000 --rates 0.01 0.05 0.10
python -m simulation.inject_poison --in data/sample/clean.csv --out poisoned.csv --truth-out truth.csv --rate 0.05
```

### 5.5 Tests

```bash
pytest -q
```

### 5.6 Configuration

Copy `.env.example` to `.env` to override defaults: weights, τ, cost ratio, seed, paths, upload limit, clinical ranges, model hyperparameters, and `HDPD_PASSWORD`. Streamlit theme and 200 MB upload cap live in `.streamlit/config.toml`.

---

## 6. Results (recorded, synthetic data only)

From `scripts/run_demo.py` and `scripts/run_benchmark.py`. **No accuracy is claimed without a recorded run.**

| Dataset / injection rate | Recall | FPR | Dup catch | Temporal catch | Rows/sec | Config |
|---|---|---|---|---|---|---|
| Demo n=1050, 5% (numpy fallback) | 1.00 | 0.025 | exact 1.0 / near 1.0 | 1.0 | n/a | τ=0.60, α=.35 β=.40 γ=.25, seed=42 |
| Benchmark n=525, 5% (numpy fallback) | 0.80 | 0.02 | exact 1.0 / near 0.167 | 1.0 | 2830.87 | τ=0.60, α=.35 β=.40 γ=.25, seed=42 |
| Demo n=1050, 5% (full sklearn+torch) | 1.00 | 0.049 | exact 1.0 / near 1.0 | 1.0 | n/a | τ=0.60, α=.35 β=.40 γ=.25, seed=42 |
| Benchmark n=505, 1% (full deps) | 1.00 | 0.030 | exact 1.0 / near 0.0 | 1.0 | 2343.95 | τ=0.60, α=.35 β=.40 γ=.25, seed=42 |
| Benchmark n=525, 5% (full deps) | 1.00 | 0.050 | exact 1.0 / near 1.0 | 1.0 | 2578.98 | τ=0.60, α=.35 β=.40 γ=.25, seed=42 |
| Benchmark n=550, 10% (full deps) | 1.00 | 0.064 | exact 1.0 / near 1.0 | 1.0 | 2543.57 | τ=0.60, α=.35 β=.40 γ=.25, seed=42 |

Near-duplicate catch varies on tiny samples; at 1% injection on n=505 no near-duplicate rows happened to be injected. Larger runs are needed for stable near-dup metrics.

### Acceptance tests (Report Appendix D)

| ID | Scenario | Status | Evidence |
|---|---|---|---|
| TC01 | Valid EHR CSV ingest | Pass | `tests/test_tc01_ingest.py` |
| TC02 | Duplicate rows flagged | Pass | `tests/test_tc02_duplicates.py` |
| TC03 | Inverted timestamps flagged | Pass | `tests/test_tc03_tc04_rules.py` |
| TC04 | Out-of-range vitals flagged | Pass | `tests/test_tc03_tc04_rules.py` |
| TC05 | Subtle multivariate poison flagged | Pass | `tests/test_tc05_multivariate.py` |
| TC06 | Admin override → Clean + audit entry | Pass | `tests/test_tc06_tc07_override_export.py` + UI QA |
| TC07 | Export contains zero quarantined rows | Pass | `tests/test_tc06_tc07_override_export.py` + UI QA |
| TC08 | Malformed/empty CSV → graceful error | Pass | `tests/test_tc08_malformed.py` (+ upload-size test) |

Headless Streamlit QA: 10/10 pages rendered cleanly with both empty and populated sessions; the Admin override wrote an audit entry and Export rendered the clean CSV download button.

---

## 7. Decisions & assumptions

| # | Decision | Reason |
|---|---|---|
| D1 | `R = 0.35·S_IF + 0.40·S_AE + 0.25·S_rule`; flag if `R ≥ τ` or `S_rule = 1.0` | Report Eq. 5.1 |
| D2 | `S_IF = 2^(-E[h]/c(ψ))`; `S_AE = min(1, MSE/P99_clean)` | Report Eq. 4.1, 4.2 |
| D3 | τ from `C_FN·FN + C_FP·FP`, 5:1 cost ratio | Report Eq. 5.2; ratio is our assumption |
| D4 | Train IF and AE on clean reference only | No labeled poison in practice |
| D5 | Fully local; SQLite for the prototype | Privacy constraint |
| D6 | No LLM in the detection path | Reproducibility and auditability |
| D7 | Synthetic data first; real de-identified data only as a stretch | Access/credentialing, privacy |
| D8 | PyTorch AE on CPU is sufficient | Small tabular model |
| D9 | Near-duplicates = random-hyperplane LSH + distance verification | False-match control |

Introduced assumptions awaiting guide sign-off: default clinical ranges and soft-rule scores, the 5:1 cost ratio, AE architecture `d→16→8→16→d`, and the 200 MB upload limit.

---

## 8. Limitations & safety

- Synthetic/demo validation only; no real PHI. **Do not upload real patient data to the hosted demo.**
- The hosted app uses a shared password, not real authentication, and all visitors share one SQLite store that resets on restart. The Analyst/Admin switch is a demo control.
- A flag means "suspicious, needs human review", not proven malicious. Rare genuine conditions may be flagged by the unsupervised detectors.
- SQL import, HL7/FHIR streaming, DICOM/genomics, federated auditing, clinical diagnosis and billing are explicitly out of scope.
- No GPU required; the NumPy fallback is weaker than the full PyTorch/scikit-learn stack.
- The UI makes no external network requests (local font stack only).

---

## 9. Open questions / next steps

- Guide sign-off on clinical rule ranges, soft-rule scores and final default τ.
- Which public de-identified dataset (if any) to use for validation; MIMIC-IV access feasibility.
- Whether SQL import is needed in the prototype.
- Stable near-duplicate and throughput metrics at 10k/50k/100k rows.
- Optional stretch: PostgreSQL option, SHAP-style attributions, public dataset validation.

---

## 10. Documentation index

| File | Contents |
|---|---|
| `PRD.md` | Product requirements, users, features, goals, risks |
| `Architecture.md` | Layers, schema, tables, class design, decisions |
| `rules.md` | Engineering rules, clinical rules, error handling, privacy checklist |
| `phases.md` | Phase-by-phase build plan with Done-when criteria |
| `design.md` | Visual design system, palette, components, layout |
| `memory.md` | Living project memory: decisions, results, handoff state |
