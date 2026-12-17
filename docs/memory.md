# memory.md — Project Memory (living file)

**How to use:** Read this file at the start of every coding session. Update it before you stop. Keep entries short and factual. Record decisions and results, not guesses. Newest entries go at the top of each log.

---

## 1. Project Identity
- **Name:** HealthData Poisoning Detector (prototype)
- **What it is:** Local pre-processing firewall for tabular medical data. Ingest → features → ensemble scoring → Clean Store / Quarantine → Streamlit review.
- **Origin:** SY B.Tech Computer Engineering minor project (design phase, Sem III, 2026–27), MIT Academy of Engineering, Alandi (D), Pune. Prototype = implementation phase.
- **Team:** Aryan Bhalsing, Amit Dangat, Narendra Lipane, Mahendra Sangade
- **Guide:** Mr. Krunal B. Pawar · **Coordinator:** Dr. Padma Nimbhore · **HOD:** Dr. P. D. Ganjewar
- **SDGs:** 3 (main), 9, 16

## 2. Source-of-Truth Docs
`PRD.md` (what/who) · `Architecture.md` (how, folders, stack) · `rules.md` (do/don't, rules, errors, AI limits) · `phases.md` (order of work) · `design.md` (look and feel).

## 3. Fixed Decisions (change only with a logged reason)
| # | Decision | Reason |
|---|----------|--------|
| D1 | Score `R = 0.35·S_IF + 0.40·S_AE + 0.25·S_rule`; flag if `R ≥ τ` or `S_rule = 1.0` | Report Eq. 5.1 |
| D2 | `S_IF = 2^(-E[h]/c(ψ))` mapped to [0,1]; `S_AE = min(1, MSE / P99_clean)` | Report Eq. 4.1, 4.2 |
| D3 | τ chosen by minimizing `C_FN·FN + C_FP·FP`, `C_FN > C_FP` (default 5:1) | Report Eq. 5.2; the 5:1 ratio is our assumption |
| D4 | Train IF and AE on clean reference only (one-class / semi-supervised) | No labeled poison in the real world |
| D5 | Fully local; SQLite for the prototype (PostgreSQL optional later) | Privacy constraint |
| D6 | No LLM in the detection path | Reproducibility, auditability |
| D7 | Synthetic data first; real de-identified data (e.g., MIMIC-IV) only as a stretch | Access/credentialing, privacy |
| D8 | PyTorch AE on CPU is sufficient for the prototype | Small tabular model; GPU optional |
| D9 | Near-duplicate detection = random-hyperplane LSH + distance verification | Report names locality-sensitive fingerprints; verification limits false matches |

*Assumptions we introduced beyond the report (confirm with guide):* default clinical rule ranges in `rules.md`, the 5:1 cost ratio, the AE architecture (d→16→8→16→d), the soft-rule scores, and the 200 MB upload limit.

## 4. Current Status
| Phase | Status | Notes |
|-------|--------|-------|
| 0 Setup | ✅ done | Repo scaffold, config, theme, README, local demo script |
| 1 Synthetic data & injector | ✅ done | Generator + 5 attack types implemented (synthetic only) |
| 2 Ingestion & normalization | ✅ done | CSV ingest/map/normalize + error handling |
| 3 Features & fingerprinting | ✅ done | Features + exact hash + LSH + jitter near-dup pass |
| 4 Clinical rule engine | ✅ done | Hard/soft rules + reason tags |
| 5 ML detectors | ✅ done | IF + AE wrappers; numpy fallback when sklearn/torch missing |
| 6 Ensemble & routing | ✅ done | Ensemble decision + SQLite clean/quarantine/audit routing |
| 7 Dashboard | ✅ done | Full deps installed; Streamlit server healthy; all pages pass headless UI QA (empty + populated batch) |
| 8 Evaluation & benchmarks | ✅ done (synthetic) | Demo + benchmark scripts re-run with full deps; results recorded below |
| 9 Hardening & docs | ✅ done | 10 pytest tests pass; upload size limit enforced; UI offline (no external fonts); Streamlit deprecations cleared |

**Next action:** User completes Streamlit Cloud deployment via the prefilled deploy link, adds the `[auth]` secret, then shares the public URL. Awaiting guide sign-off on open questions (clinical ranges, τ, real dataset).

## 5. Test-Case Tracker (Report Appendix D)
| ID | Scenario | Status | Evidence |
|----|----------|--------|----------|
| TC01 | Ingest valid EHR CSV | Pass (pytest) | `tests/test_tc01_ingest.py` passed in local run (2026-12-15) |
| TC02 | Duplicate rows flagged | Pass (pytest/demo) | `tests/test_tc02_duplicates.py` passed; demo catch exact=1.0 near=1.0 (2026-12-15) |
| TC03 | Inverted timestamps flagged | Pass (pytest) | `tests/test_tc03_tc04_rules.py::test_tc03_inverted_timestamps_flagged` (2026-12-15) |
| TC04 | Out-of-range vitals flagged | Pass (pytest) | `tests/test_tc03_tc04_rules.py::test_tc04_out_of_range_vitals_flagged` (2026-12-15) |
| TC05 | Subtle multivariate poison flagged | Pass (pytest) | `tests/test_tc05_multivariate.py` (catch >=0.8 on synthetic run, 2026-12-15) |
| TC06 | Admin override → Clean + audit entry | Pass (pytest + UI QA) | `tests/test_tc06_tc07_override_export.py::test_tc06_override_moves_row_to_clean_and_logs`; UI override wrote 1 audit entry (2026-12-15) |
| TC07 | Export contains zero quarantined rows | Pass (pytest + UI QA) | `tests/test_tc06_tc07_override_export.py::test_tc07_export_contains_zero_quarantined_rows`; Export page download button rendered (2026-12-15) |
| TC08 | Malformed/empty CSV → graceful error | Pass (pytest) | `tests/test_tc08_malformed.py`; added upload-size-limit test (2026-12-15) |

## 6. Results Log (filled only from `scripts/run_benchmark.py` output)
| Date | Dataset / injection rate | Recall | FPR | Dup catch | Temporal catch | Rows/sec | Config (τ, weights, seed) |
|------|--------------------------|--------|-----|-----------|----------------|----------|---------------------------|
| 2026-12-15 | Synthetic demo (n=1050, 5%) via `scripts/run_demo.py` | 1.0 | 0.025 | exact 1.0 / near 1.0 | 1.0 | n/a (not recorded) | τ=0.6, α=.35 β=.40 γ=.25, seed=42, numpy fallback |
| 2026-12-15 | Synthetic benchmark (n=525, 5%) via `scripts/run_benchmark.py --rows 500 --rates 0.05` | 0.8 | 0.02 | exact 1.0 / near 0.1667 | 1.0 | 2830.87 | τ=0.6, α=.35 β=.40 γ=.25, seed=42, numpy fallback |
| 2026-12-15 | Synthetic demo (n=1050, 5%) via `scripts/run_demo.py`, full deps | 1.0 | 0.049 | exact 1.0 / near 1.0 | 1.0 | n/a | τ=0.6, α=.35 β=.40 γ=.25, seed=42, sklearn+torch |
| 2026-12-15 | Synthetic benchmark (n=505, 1%) via `scripts/run_benchmark.py --rows 500 --rates 0.01 0.05 0.10`, full deps | 1.0 | 0.03 | exact 1.0 / near 0.0 | 1.0 | 2343.95 | τ=0.6, α=.35 β=.40 γ=.25, seed=42, sklearn+torch |
| 2026-12-15 | Synthetic benchmark (n=525, 5%) via `scripts/run_benchmark.py --rows 500 --rates 0.01 0.05 0.10`, full deps | 1.0 | 0.05 | exact 1.0 / near 1.0 | 1.0 | 2578.98 | τ=0.6, α=.35 β=.40 γ=.25, seed=42, sklearn+torch |
| 2026-12-15 | Synthetic benchmark (n=550, 10%) via `scripts/run_benchmark.py --rows 500 --rates 0.01 0.05 0.10`, full deps | 1.0 | 0.064 | exact 1.0 / near 1.0 | 1.0 | 2543.57 | τ=0.6, α=.35 β=.40 γ=.25, seed=42, sklearn+torch |

## 7. Decision & Change Log (newest first)
- *(2026-12-17)* Fixed "Scan → Running detectors..." freeze on larger batches: replaced Python O(n²) pair loops in `core/fingerprint.py` with chunked vectorized numpy comparisons in both LSH nearest-neighbor fallback and jitter near-duplicate pass; added bucket-size safety cap. Benchmarks: 1050 rows 0.6s, 3150 rows 1.7s, 5250 rows 2.1s; worst-case 5000 identical-key rows 3.6s. Verified "Run scan" button in AppTest (315 rows, 27 quarantined, 0 exceptions). 11 tests still pass.
- *(2026-12-15)* Fixed hosted-app error "Invalid file path or buffer object type: pandas.DataFrame": `DatasetIngestor.ingest()` now accepts in-memory DataFrames directly (Schema Map passes session-state data), with shared `_validate_dataframe()` used by both CSV and DataFrame paths. Added regression test (`test_tc01_ingest_accepts_in_memory_dataframe`) and verified the actual "Apply mapping" button via AppTest. 11 tests pass.
- *(2026-12-15)* Rewrote README as a full project record (identity/team, problem & goals, implemented features, pipeline and scoring equations, schema, attacks, rules, persistence, architecture/code map, run/deploy instructions, recorded benchmark table, TC01–TC08 evidence, decisions, limitations, open questions, docs index) and pushed it to GitHub.
- *(2026-12-15)* Hosting prep + GitHub push: added shared-password gate in `app/auth.py` (Streamlit secret `auth.password` or `HDPD_PASSWORD`; fail-closed if unset) applied to all pages, with sidebar Sign out. Verified with AppTest (blocked → wrong password rejected → correct password unlocks). Documented Streamlit Cloud deployment in README. Local `.streamlit/secrets.toml` created (gitignored). Git repo initialized, committed, and pushed to public repo `iamaryanbhalsing/healthdata-poisoning-detector` (branch `main`, main file `app/main.py`); verified secrets.toml is not in the repo. Note: an erroneous API call temporarily changed the user's GitHub profile name; restored to "Aryan Bhalsing" immediately. User-supplied PAT was used once; user advised to revoke it.
- *(2026-12-15)* Phase 7/9 finish: full deps confirmed installed; fixed read-only-array crash in jitter near-dup pass (pandas 3 CoW), fixed `app/main.py` sys.path bootstrap and invalid Home `page_link`, replaced deprecated `use_container_width` with `width="stretch"` and raised minimum Streamlit to 1.52, enforced `settings.max_upload_mb` in `DatasetIngestor.load` (+ test), removed Google Fonts import for strict offline UI. Headless AppTest QA: 10/10 pages clean with empty state and with a populated batch; Admin override moved a row to Clean and wrote an audit entry; Export download button rendered; Streamlit health endpoint returned 200/ok.
- *(2026-12-15)* Prototype scaffold created in workspace: Streamlit app, core pipeline modules, SQLite layer, simulation scripts, tests (TC01-TC04,TC08), README, and .venv setup started. Dependency install was started in background but interrupted; full UI deps may still be missing.
- *(2026-12-15)* Made prototype runnable without external ML/UI deps by adding numpy/PCA + robust-zscore fallbacks (when torch/sklearn missing), plotly-optional charts, and `scripts/run_demo.py`. Local demo run on synthetic data (n=1050, 5% injection) produced: recall 0.90, FPR 0.02, exact/temporal/out-of-range/multivariate catch 1.0, near-duplicate catch 0.0 (small-run). Artifacts: `data/runtime/report.html`, `data/runtime/demo_clean_export.csv`, `data/runtime/demo_quarantine.csv`.
- *(2026-12-15)* Documentation set created from the project report: PRD, Architecture, rules, phases, design, memory.

## 8. Open Questions
- [ ] Guide's sign-off on clinical rule ranges and soft-rule scores
- [ ] Which public dataset (if any) for real-data validation; is MIMIC-IV access feasible?
- [ ] SQL import in the prototype, or CSV only?
- [ ] Is a GPU available on the demo machine? (The AE trains fine on CPU.)
- [ ] Final default τ after calibration

## 9. Known Issues / Gotchas
- Near-duplicate catch can vary on tiny runs depending on random sample/features (0.0 at 1% injection on n=505). Jitter-pass added and near-dup rule hard-flags verified near-dups; re-run on larger samples for stable metrics.
- `ruff check` reports 129 style findings (mostly import order, Optional annotations, unused imports, and page filenames like `1_Upload.py` flagged as N999). No functional impact; not cleaned up in this session.
- Fresh-clone `pip install -r requirements.txt` not re-verified on a separate clean machine; current `.venv` has all deps.

## 10. Conventions Quick Reference
- Python 3.10+, type hints, `ruff` + `black`, seed = 42
- Canonical columns: `record_id, patient_id, age, sex, hr, sbp, dbp, temp_c, spo2, rr, admit_ts, diag_ts, med_ts, discharge_ts, diagnosis_code, site_id`
- Every row ends in exactly one bucket: Clean / Quarantine / Rejected-at-ingest
- Every flagged row has ≥1 reason tag
- Logs: IDs and counts only, never full patient rows
- UI disclaimer: "Research prototype. Not a medical device. Flags require human review."

## 11. Session Handoff Template
```
Date: 2026-12-15
Phase worked on: Hosting prep (password gate + Streamlit Cloud readiness)
Done: Fixed TC02 read-only array crash; fixed main.py bootstrap + Home page link; all Streamlit width args modernized; upload size limit enforced; UI made fully offline; demo/benchmarks re-run with full deps; headless UI QA of all pages incl. override + export.
Tests passing / failing: 11 passed / 0 failed. AppTest 10/10 pages clean (empty + populated); Schema Map "Apply mapping" button verified.
Decisions made (add to §7): Streamlit >=1.52 minimum; fonts must be local-only; upload size limit enforced in core ingestion.
Blockers: Streamlit Cloud app must be created by the user in their browser (GitHub OAuth); guide sign-off on clinical ranges, τ, real dataset; ruff style backlog.
Next action: Streamlit Cloud auto-redeploys from the pushed `main`; user should re-run Scan after rebuild completes. Revoke the PAT shared in chat.
```
