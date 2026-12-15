# rules.md — Engineering Rules for the Prototype

Read this before writing any code. It applies to human developers and AI coding assistants.

## 1. What to Use

| Need | Use |
|------|-----|
| Dataframes | `pandas`, `numpy` |
| Outlier model | `sklearn.ensemble.IsolationForest` (map `score_samples` to [0,1] via min-max on reference data) |
| Scaling | `sklearn.preprocessing.StandardScaler` (fit on clean reference only) |
| Autoencoder | `torch` — small MLP (d → 16 → 8 → 16 → d), MSE loss, Adam, early stopping |
| Near-duplicates | Random-hyperplane LSH on scaled numeric vector, verified by distance check; exact duplicates by SHA-256 of canonical row string |
| UI | `streamlit`, `plotly` |
| DB | `sqlalchemy` + SQLite |
| Config/validation | `pydantic` v2, `pydantic-settings` |
| Tests | `pytest` |
| Lint/format | `ruff`, `black` |

Pin versions in `requirements.txt`. Use a virtualenv.

## 2. What to Avoid
- **No network calls with patient data.** No cloud APIs, telemetry, hosted LLM calls, or external logging inside `core/` or `data_layer/`.
- **No real patient data in the repo.** Synthetic only in `data/sample/`. Add `data/runtime/`, `models/` and any real files to `.gitignore`.
- **No fitting scalers or models on the uploaded batch itself.** That lets poison shape the baseline. Fit on the clean reference.
- **No `eval`/`exec`, `pickle.load` on user-supplied files, or unsanitized SQL.** Use SQLAlchemy parameters. Save models with `joblib` or `torch.save(state_dict)` and load only from `models/`.
- **No black-box flags.** Never emit a flagged row without a reason tag.
- **No silent row dropping.** Every input row ends in exactly one of: Clean, Quarantine, or Rejected-at-ingest (with reason).
- **No heavy extras:** no Spark, Kafka, Docker orchestration, auth providers, or deep-learning frameworks other than PyTorch in the prototype.
- **No claimed accuracy** in README, slides, or UI unless produced by `scripts/run_benchmark.py` on recorded data. The report explicitly commits to not inventing numbers.
- Don't put business logic in Streamlit pages. Pages call `core/` functions only.

## 3. Clinical Rule Set (deterministic, `core/detectors/rules.py`)
Values are configurable in `core/config.py`. These defaults are physiological plausibility limits, not diagnostic thresholds. Have them reviewed by the guide before the final demo.

**Hard rules (S_rule = 1.0, always quarantine):**
| Rule ID | Condition | Tag |
|---------|-----------|-----|
| T1 | `discharge_ts < admit_ts` | "Impossible treatment timeline: discharge before admission" |
| T2 | `diag_ts < admit_ts` or `med_ts < admit_ts` | "Impossible treatment timeline: event before admission" |
| T3 | `med_ts > discharge_ts` | "Medication after discharge" |
| V1 | `hr` outside 10–300 bpm | "Out-of-range physiological value: HR" |
| V2 | `sbp` outside 30–300 or `dbp` outside 10–200 mmHg | "Out-of-range physiological value: BP" |
| V3 | `sbp <= dbp` | "Impossible BP: systolic ≤ diastolic" |
| V4 | `temp_c` outside 25–45 | "Out-of-range physiological value: Temp" |
| V5 | `spo2` outside 30–100 | "Out-of-range physiological value: SpO2" |
| V6 | `age` outside 0–120 | "Out-of-range physiological value: age" |
| D1 | Exact duplicate of another row (same canonical hash) | "Exact duplicate record" |

**Soft rules (S_rule between 0 and 1, contribute to R):**
| Rule ID | Condition | Score |
|---------|-----------|-------|
| S1 | Vital within plausible range but extreme (beyond 1st/99th percentile of reference) | 0.4 |
| S2 | Shock index (HR/SBP) > 1.3 while discharged-stable flag or very short LOS | 0.6 |
| S3 | Near-duplicate trajectory (LSH match, distance < ε) | 0.8 |
| S4 | Implausibly short or long gaps between events (outside reference 0.5–99.5 percentile) | 0.5 |

`S_rule = max(rule scores)`. Tags list every rule that fired.

## 4. Scoring Rules
- All three component scores are clipped to [0, 1].
- Defaults: α=0.35, β=0.40, γ=0.25. Weights must sum to 1 (validate in `config.py`).
- Flag if `R ≥ τ` **or** `S_rule == 1.0`.
- τ is chosen by `calibration.py` (minimize `C_FN·FN + C_FP·FP`, `C_FN > C_FP`, default 5:1) on a validation set with injected poison. It is user-adjustable in the dashboard.
- AE normalization uses P99 of reconstruction error on clean reference data, stored with the model artifact.
- Missing value handling: rules skip missing fields. Models use median imputation fitted on reference. Missing timestamps add a tag "Missing timestamp", not a flag by itself.

## 5. Error Handling
| Situation | Behavior |
|-----------|----------|
| Empty file, no header, wrong encoding, not CSV | Raise `IngestError`; UI shows `st.error` banner with a plain message. No stack trace in the UI (TC08). |
| Required column unmapped | Block scan; highlight the missing mapping. |
| Unparseable timestamp / non-numeric vital | Coerce to NaN, count per column, show warning with counts; flag the row "Unparseable value". |
| Model artifact missing | Show "Train baseline first" with the button/command. |
| DB error | Roll back the transaction, show an error, log it. Never half-write a batch. |
| Unexpected exception | Catch at the page level, log with traceback to `data/runtime/app.log`, show a generic error. |

Use custom exceptions in `core/errors.py` (`IngestError`, `SchemaError`, `ModelNotReadyError`). Log with `logging`, never `print`, and never log full patient rows (IDs and counts only).

## 6. Code Standards
- Type hints on all public functions. Docstrings state inputs/outputs and units.
- One responsibility per module. Pure functions in `core/` where possible.
- Seeds from config (`seed=42`) for IF, torch, numpy, data generator.
- Vectorize with pandas/numpy; no row-by-row Python loops over 100k rows in the hot path (rules must be vectorized masks).
- Each TC01–TC08 has a pytest. A phase is not done until its tests pass.
- Commit small, with messages like `feat(rules): add temporal hard rules`.

## 7. Boundaries of AI (system behavior and AI-assistant behavior)

**The product (system):**
- It is a **data-integrity screening tool**, not a clinical decision tool. It never diagnoses, recommends treatment, or edits a record's values.
- A flag means "suspicious, needs human review", not "proven malicious".
- Only a human admin can override a flag; every override is logged (role, time, record).
- Show the UI disclaimer: *"Research prototype. Not a medical device. Flags require human review."*
- Show model limits where relevant: unsupervised detectors can flag rare genuine cases.
- Never use an LLM in the detection path. Detection is IF + AE + rules only, so results are reproducible and auditable.

**AI coding assistants working on this repo:**
- Don't invent datasets, metrics, citations, or benchmark numbers. Generate data with the simulator and report what the scripts print.
- Don't change the scoring equation, default weights, or hard-rule set without recording the decision in `memory.md`.
- Don't add dependencies or network calls without asking.
- If a requirement is ambiguous, ask or record the assumption in `memory.md`; don't silently guess.
- Don't touch files outside the repo or any real patient data.

## 8. Security & Privacy Checklist
- [ ] Runs offline (verify by disabling the network)
- [ ] No PHI in logs, tests, or sample files
- [ ] Uploaded files read into memory/temp dir, deleted after the session; size limit (default 200 MB) enforced
- [ ] CSV injection guarded on export (prefix `=`, `+`, `-`, `@` cells with `'`)
- [ ] Parameterized DB queries only
- [ ] Models loaded only from `models/`
