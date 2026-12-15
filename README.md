# HealthData Poisoning Detector (Prototype)

Local pre-processing firewall for tabular medical data. It scans CSV records for poisoning/tampering signals, assigns a risk score `R(x)`, and routes suspicious rows to a quarantine queue with reason tags.

> Research prototype. Not a medical device. Flags require human review.

## What this prototype includes
- CSV ingest + schema mapping + normalization
- Feature extraction (time deltas, shock index, BP/age ratio, etc.)
- Exact + near-duplicate fingerprinting (SHA-256 + random-hyperplane LSH)
- Clinical rule engine (hard/soft rules, reason tags)
- Isolation Forest + PyTorch Autoencoder anomaly scoring
- Ensemble scoring: `R = 0.35*S_IF + 0.40*S_AE + 0.25*S_rule`
- SQLite persistence (batches, staging, scores, clean store, quarantine, audit log)
- Streamlit dashboard (upload, map, scan, overview, quarantine review, export, evaluation, audit log)
- Synthetic data generator + poisoning injector for demo/evaluation

## Quick start (no external data needed)

### Option A — fastest working demo (no extra packages)
This runs end-to-end using only Python + numpy/pandas (already common on many systems). It generates synthetic data, trains the baseline, scores records, exports clean/quarantine CSVs, and writes an HTML report.

```bash
cd /home/kali/HealthData_Poisoning_Detector_Docs
python3 scripts/run_demo.py
```

Open the report:
- `data/runtime/report.html`

Outputs:
- `data/sample/demo_clean.csv` (synthetic clean reference)
- `data/sample/demo_poisoned.csv` (synthetic poisoned input)
- `data/runtime/demo_clean_export.csv` (clean export)
- `data/runtime/demo_quarantine.csv` (quarantined rows)

### Option B — full Streamlit dashboard
Install dependencies (internet/package index required):

```bash
cd /home/kali/HealthData_Poisoning_Detector_Docs
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/main.py
```

## Demo workflow (5 minutes)
1. Open **Upload** and click **Generate demo dataset** (creates synthetic poisoned CSV in-session).
2. Open **Schema Map** and click **Apply mapping** (defaults auto-detected for demo data).
3. Open **Scan**, click **Train baseline on synthetic clean data** (first time only), then **Run scan**.
4. Open **Overview** to see integrity/risk charts.
5. Open **Quarantine Review** (switch role to Admin in sidebar) to inspect tags and override a row.
6. Open **Export** to download clean CSV (quarantined rows excluded).
7. Open **Evaluation** to run a synthetic benchmark (Recall/FPR/catch rates).

## CLI scripts

Train baseline:

```bash
python scripts/train_baseline.py --n 5000
```

Run benchmark:

```bash
python scripts/run_benchmark.py --rows 2000 --rates 0.01 0.05 0.10
```

## Hosted demo (Streamlit Cloud)

The app is protected by a shared password. On Streamlit Cloud, add this secret in
**App settings → Secrets** (it is never committed to git):

```toml
[auth]
password = "choose-a-strong-password"
```

Locally, the same value can be supplied via `.streamlit/secrets.toml` (gitignored)
or the `HDPD_PASSWORD` environment variable. If neither is set, the app blocks
access rather than serving an unprotected page. Use **Sign out** in the sidebar to
end a session.

To deploy:
1. Push this folder to a GitHub repository.
2. In Streamlit Cloud, create a new app pointing at that repo.
3. Set **Main file path** to `app/main.py`.
4. Add the `[auth]` secret above and deploy.

Deployment notes: the SQLite store lives inside the Cloud container, so batches
reset on restart and all visitors share one store. The Admin role switch is a
demo control, not real authentication. Do not upload real patient data.

## Tests

```bash
pytest -q
```

## Project layout
See `Architecture.md` for the full structure. Main code:
- `app/` - Streamlit UI
- `core/` - ingestion, features, detectors, ensemble, scoring
- `data_layer/` - SQLite models/repository
- `simulation/` - synthetic generator + poison injector
- `scripts/` - training/benchmark scripts
- `tests/` - TC-style tests

## Safety / scope notes
- Runs locally; no patient data is sent externally by the app code.
- Uses synthetic data for demos/tests.
- Flags are suspicious/needs-review signals, not proof of maliciousness.
- No LLM is used in the detection path.
- CSV exports are sanitized against spreadsheet formula injection.
- The UI uses locally available fonts only; it makes no external network requests.

## Known prototype limitations
- Synthetic/demo validation only (no real PHI). Real dataset validation (e.g. MIMIC-IV) is out of scope here.
- The fallback ML backend (when sklearn/torch are unavailable) is weaker than the full stack; install `requirements.txt` for the intended IF+AE implementation.
- No real auth/SSO; role switch is demo-only.
- Not a medical device and not for clinical decision-making.
