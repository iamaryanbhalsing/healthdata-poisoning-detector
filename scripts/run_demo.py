"""Run an end-to-end local demo without external services.

This produces:
- data/sample/demo_clean.csv
- data/sample/demo_poisoned.csv
- data/sample/demo_ground_truth.csv
- data/runtime/demo_scored.csv
- data/runtime/demo_clean_export.csv
- data/runtime/demo_quarantine.csv
- data/runtime/report.html
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import settings
from core.scoring import fit_baseline, score_dataset, save_artifacts
from core.router import partition
from simulation.generate_clean import generate_clean_ehr
from simulation.inject_poison import inject_poison, summarize_ground_truth


def _html_escape(s: object) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_report(scored, clean_df, quarantined_df, summary: dict, out: Path) -> None:
    total = len(scored)
    flagged = int(scored["flagged"].sum())
    clean_n = total - flagged
    integrity = (clean_n / total * 100) if total else 0
    # reason counts
    reasons = {}
    for tags in quarantined_df.get("tags", []):
        if isinstance(tags, list):
            for t in tags:
                reasons[t] = reasons.get(t, 0) + 1
    reason_rows = "".join(
        f"<tr><td>{_html_escape(k)}</td><td>{v}</td></tr>"
        for k, v in sorted(reasons.items(), key=lambda x: -x[1])[:15]
    ) or "<tr><td colspan='2'>No flagged rows</td></tr>"

    q_rows = ""
    show_cols = [c for c in ["record_id","patient_id","risk","s_if","s_ae","s_rule","decision","tags"] if c in quarantined_df.columns]
    for _, r in quarantined_df.sort_values("risk", ascending=False).head(25).iterrows():
        q_rows += "<tr>" + "".join(f"<td>{_html_escape(r.get(c,''))}</td>" for c in show_cols) + "</tr>"
    if not q_rows:
        q_rows = "<tr><td colspan='8'>No quarantined rows</td></tr>"

    html = f"""<!doctype html>
<html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>HDPD Demo Report</title>
<style>
body{{font-family:Inter,system-ui,Arial,sans-serif;background:#F7FAFC;color:#0F172A;margin:0;padding:24px}}
.wrap{{max-width:1200px;margin:0 auto}}
.card{{background:#fff;border:1px solid #E2E8F0;border-radius:12px;padding:16px;margin-bottom:16px;box-shadow:0 1px 2px rgba(15,23,42,.06)}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}}
.metric .label{{color:#64748B;font-size:13px}} .metric .value{{font-size:28px;font-weight:700}}
h1{{margin:0 0 6px 0}} .muted{{color:#64748B}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th,td{{border-bottom:1px solid #E2E8F0;padding:8px;text-align:left;vertical-align:top}}
th{{color:#334155;background:#F8FAFC}} .pill{{display:inline-block;padding:2px 8px;border-radius:999px;background:#FEE2E2;color:#991B1B;font-size:12px}}
.notice{{background:#EFF6FF;border-left:4px solid #2563EB;padding:10px 14px;border-radius:8px}}
code{{background:#F1F5F9;padding:2px 5px;border-radius:4px}}
</style></head>
<body><div class='wrap'>
  <div class='card'>
    <h1>HealthData Poisoning Detector — Demo Report</h1>
    <div class='muted'>Local synthetic-data prototype run. Generated from <code>scripts/run_demo.py</code>.</div>
  </div>
  <div class='notice card'><strong>Notice:</strong> Research prototype. Not a medical device. Flags require human review.</div>
  <div class='grid'>
    <div class='card metric'><div class='label'>Total records</div><div class='value'>{total}</div></div>
    <div class='card metric'><div class='label'>Clean</div><div class='value'>{clean_n}</div></div>
    <div class='card metric'><div class='label'>Quarantined</div><div class='value'>{flagged}</div></div>
    <div class='card metric'><div class='label'>Integrity %</div><div class='value'>{integrity:.1f}%</div></div>
  </div>
  <div class='card'>
    <h3>Run summary</h3>
    <pre>{_html_escape(json.dumps(summary, indent=2))}</pre>
  </div>
  <div class='card'>
    <h3>Top reason tags</h3>
    <table><thead><tr><th>Reason</th><th>Count</th></tr></thead><tbody>{reason_rows}</tbody></table>
  </div>
  <div class='card'>
    <h3>Quarantined records (top 25 by risk)</h3>
    <table><thead><tr>{''.join(f'<th>{_html_escape(c)}</th>' for c in show_cols)}</tr></thead><tbody>{q_rows}</tbody></table>
  </div>
  <div class='card muted'>
    <p>Artifacts: <code>data/runtime/demo_scored.csv</code>, <code>data/runtime/demo_clean_export.csv</code>, <code>data/runtime/demo_quarantine.csv</code></p>
  </div>
</div></body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")


def main() -> None:
    settings.ensure_dirs()
    n = 1000
    rate = 0.05

    clean = generate_clean_ehr(n=n, seed=settings.seed)
    poisoned, truth = inject_poison(clean, rate=rate, seed=settings.seed)

    clean_path = settings.sample_dir / "demo_clean.csv"
    poisoned_path = settings.sample_dir / "demo_poisoned.csv"
    truth_path = settings.sample_dir / "demo_ground_truth.csv"
    clean.to_csv(clean_path, index=False)
    poisoned.to_csv(poisoned_path, index=False)
    truth.to_csv(truth_path, index=False)

    artifacts = fit_baseline(clean)
    save_artifacts(artifacts)
    scored = score_dataset(poisoned, artifacts, tau=settings.tau)
    clean_out, quarantine_out = partition(scored)

    scored_path = settings.runtime_dir / "demo_scored.csv"
    clean_export_path = settings.runtime_dir / "demo_clean_export.csv"
    quarantine_path = settings.runtime_dir / "demo_quarantine.csv"
    scored.to_csv(scored_path, index=False)
    clean_out.to_csv(clean_export_path, index=False)
    quarantine_out.to_csv(quarantine_path, index=False)

    # Simple evaluation summary
    merged = scored.merge(truth, on="record_id", how="left")
    merged["is_poison"] = merged["is_poison"].fillna(0).astype(int)
    y_true = merged["is_poison"]
    y_pred = merged["flagged"].astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    def catch(attack):
        sub = merged[merged["attack_type"] == attack]
        return round(float(sub["flagged"].mean()), 4) if len(sub) else None

    summary = {
        "rows_total": len(merged),
        "clean_rows": int((y_true == 0).sum()),
        "poison_rows": int((y_true == 1).sum()),
        "flagged_rows": int(y_pred.sum()),
        "recall": round(recall, 4),
        "fpr": round(fpr, 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "catch_rates": {
            "exact_duplicate": catch("exact_duplicate"),
            "near_duplicate": catch("near_duplicate"),
            "inverted_timestamp": catch("inverted_timestamp"),
            "out_of_range": catch("out_of_range"),
            "multivariate": catch("multivariate"),
        },
        "injection_summary": summarize_ground_truth(truth),
        "artifacts": {
            "clean_csv": str(clean_path),
            "poisoned_csv": str(poisoned_path),
            "ground_truth_csv": str(truth_path),
            "scored_csv": str(scored_path),
            "clean_export_csv": str(clean_export_path),
            "quarantine_csv": str(quarantine_path),
        },
    }

    (settings.runtime_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(scored, clean_out, quarantine_out, summary, settings.runtime_dir / "report.html")

    print("Demo complete.")
    print(json.dumps({k: summary[k] for k in ["rows_total","poison_rows","flagged_rows","recall","fpr","catch_rates"]}, indent=2))
    print(f"Report: {settings.runtime_dir / 'report.html'}")
    print(f"Clean export: {clean_export_path}")
    print(f"Quarantine: {quarantine_path}")


if __name__ == "__main__":
    main()
