# PRD — HealthData Poisoning Detector (Prototype)

> Source: SY Minor Project Report, MIT Academy of Engineering, Alandi (D), Pune (2026–2027).
> Team: Aryan Bhalsing, Amit Dangat, Narendra Lipane, Mahendra Sangade. Guide: Mr. Krunal B. Pawar.

## 1. Product Summary
A pre-processing **security firewall** for medical data. It sits between raw tabular health data (EHR CSVs, vital-sign time series, clinical-trial tables) and downstream AI training or analytics. Every record gets a **poisoning risk score** in [0, 1]. Suspicious records go to a **Quarantine Queue** with **human-readable reason tags**. Clean records go to a **Clean Store**. A Streamlit dashboard lets a human review, override and export.

## 2. Problem
- ETL/schema validation checks types and nulls only. It misses semantically impossible records (e.g., discharge before admission, HR 450 bpm, contradictory vitals).
- Data poisoning (even 1–5% of records) degrades diagnostic models.
- Duplicate or slightly perturbed records inflate statistics and enable claim fraud.
- Black-box outlier filters give no explanation, so admins can't tell a rare real emergency from tampering.

## 3. Goals (prototype)
| # | Goal | Maps to report |
|---|------|----------------|
| G1 | End-to-end pipeline: ingest → features → score → route | Obj. 1 |
| G2 | Detect temporal inconsistencies and out-of-range vitals | Obj. 2 |
| G3 | Detect multivariable correlation poisoning via Isolation Forest + Autoencoder | Obj. 3 |
| G4 | Explainable dashboard with row-level reason tags | Obj. 4 |
| G5 | Measured results on synthetic data with injected attacks (Recall, FPR, throughput) | Ch. 6 |

## 4. Target Users
| Role | Needs | Permissions |
|------|-------|-------------|
| **Data Analyst / Researcher** | Upload CSV, map schema, run scan, see integrity stats, export clean data | Upload, map columns, run scan, view stats, export |
| **Hospital / DB Administrator** | Tune threshold, inspect quarantined rows, override false positives, keep audit log | All analyst rights + threshold config, override, audit log |
| *Downstream ML pipeline (system actor)* | Consumes verified clean export only | Read clean export |

Prototype auth is a simple role switch in the sidebar (no real login). Real auth is out of scope.

## 5. Features

### Must have (MVP)
| ID | Feature | Source |
|----|---------|--------|
| F1 | CSV upload (SQL table import optional) | FR1 |
| F2 | Interactive schema mapping, unit/timestamp normalization | FR2 |
| F3 | Exact + near-duplicate fingerprinting | FR3 |
| F4 | Temporal validation (admission ≤ diagnosis ≤ medication ≤ discharge) | FR4 |
| F5 | Cross-variable features (BP/Age, HR/Temp, shock index = HR/SBP) | FR5 |
| F6 | Ensemble scoring: Isolation Forest + Autoencoder + clinical rules | FR6 |
| F7 | Reason tags on every flagged record | FR7 |
| F8 | Quarantine / Clean routing, admin override, clean export | FR8 |
| F9 | Dashboard: integrity summary, score histogram, flagged-record table, threshold slider | Obj. 4 |
| F10 | Audit log of overrides and exports | Roles table |
| F11 | Graceful errors for malformed / empty CSV | TC08 |

### Should have
- Synthetic data generator with poisoning injector (1 / 5 / 10%), needed to evaluate without real PHI.
- Evaluation page: Recall, FPR, duplicate catch, temporal catch, throughput.
- Per-row feature contribution explanation (reconstruction error per feature; IF top features).

### Won't have (prototype)
- DICOM / X-ray / MRI, FASTA / VCF genomics
- Live HL7 / FHIR streaming
- Federated multi-hospital auditing
- Clinical diagnosis, prescriptions, billing (explicitly out of scope in the report)
- Real authentication, cloud deployment

## 6. Core Logic (from the report)
```
S_IF(x)   = 2^( -E[h(x)] / c(ψ) )                  # Isolation Forest, in [0,1]
S_AE(x)   = min(1, ||x - x̂||² / P99)               # Autoencoder, P99 from clean reference
S_rule(x) in [0,1]                                  # deterministic rules
R(x)      = α·S_IF + β·S_AE + γ·S_rule              # defaults α=.35 β=.40 γ=.25, sum = 1
flag if R(x) ≥ τ  OR  S_rule(x) = 1.0               # hard impossibility always flags
τ* = argmin  C_FN·FN(τ) + C_FP·FP(τ),  C_FN > C_FP
```

## 7. Non-Functional Requirements
| Area | Requirement |
|------|-------------|
| Privacy | Fully local. No external API or cloud calls with patient data. |
| Explainability | Every flagged row has ≥1 reason tag. |
| Scalability | 100k rows processed in interactive time (target: scan ≤ 60 s on i5/16 GB, CPU) |
| Reliability | Bad headers, missing timestamps and empty files show an error banner, never a crash |
| Portability | Windows 11 / Ubuntu 22.04, Python 3.10+, no GPU required (GPU optional) |

## 8. Success Metrics
Measured on synthetic data, then optionally on de-identified public data (e.g., MIMIC-IV tables, if access is granted).

| Metric | Prototype target (to be confirmed by experiment, not claimed) |
|--------|------|
| Recall at 5% injection | ≥ 0.85 |
| FPR on clean data | ≤ 0.05 |
| Exact duplicate catch | 100% |
| Near-duplicate (±2% jitter) catch | ≥ 0.90 |
| Inverted-timestamp catch | 100% |
| Throughput | Report records/sec for 10k, 50k, 100k rows |

The report states that no accuracy numbers are claimed before benchmarking. Targets above are goals, not results.

## 9. Acceptance Tests (Appendix D)
TC01 valid ingest · TC02 duplicates flagged · TC03 inverted timestamps flagged · TC04 out-of-range vitals flagged · TC05 subtle multivariable poisoning flagged · TC06 admin override moves row to Clean + audit entry · TC07 export has zero quarantined rows · TC08 malformed/empty CSV shows graceful error.

## 10. Risks
| Risk | Mitigation |
|------|-----------|
| False positives on rare real disease | Rules + ML combined; reason tags; admin override |
| Heterogeneous schemas | Schema-mapping step in UI |
| No labeled poisoned data | Train on clean baseline only (one-class); inject synthetic attacks for evaluation |
| Privacy exposure | Local-only, SQLite, no network calls |
| Autoencoder tuning | Small architecture, P99 calibration, fixed seeds |

## 11. Open Questions
- Which public dataset to use for real-data validation (MIMIC-IV needs credentialing).
- Final default τ (calibrate on validation set, then fix).
- Whether SQL import is needed in the prototype or CSV only.
