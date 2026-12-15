from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import time
import streamlit as st
import pandas as pd
try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except Exception:
    px = None
    PLOTLY_AVAILABLE = False

from app.auth import require_login
from app.state import init_state
from app.components.ui import inject_css, disclaimer
from core.config import settings
from core.scoring import fit_baseline, save_artifacts, load_artifacts, score_dataset, model_paths
from simulation.generate_clean import generate_clean_ehr
from simulation.inject_poison import inject_poison

st.set_page_config(page_title="Evaluation - HDPD", page_icon="🛡️", layout="wide")
require_login()
init_state()
inject_css()
st.markdown("# 7. Evaluation")
disclaimer()

st.write("Run a synthetic benchmark to measure Recall, FPR, duplicate catch, temporal catch, and throughput. Results are computed from the current prototype code.")

RESULTS_PATH = settings.runtime_dir / "benchmark_results.json"

c1, c2 = st.columns(2)
with c1:
    n = st.number_input("Rows per run", min_value=500, max_value=20000, value=2000, step=500)
    rates = st.multiselect("Injection rates", options=[0.01, 0.05, 0.10], default=[0.01, 0.05, 0.10])
with c2:
    tau = st.slider("Tau for evaluation", 0.05, 0.95, float(st.session_state.get("tau", settings.tau)), 0.01)
    st.caption("Uses synthetic clean reference + fresh baseline trained in-memory for the benchmark run.")

def run_benchmark(n_rows: int, rates_list: list[float], tau_val: float) -> list[dict]:
    settings.ensure_dirs()
    clean_ref = generate_clean_ehr(n=max(n_rows, 2000), seed=settings.seed)
    artifacts = fit_baseline(clean_ref)
    results = []
    for rate in rates_list:
        clean = generate_clean_ehr(n=n_rows, seed=settings.seed + int(rate * 100))
        poisoned, truth = inject_poison(clean, rate=rate, seed=settings.seed + 1000 + int(rate * 100))
        t0 = time.perf_counter()
        scored = score_dataset(poisoned, artifacts, tau=tau_val)
        elapsed = time.perf_counter() - t0

        merged = scored.merge(truth, on="record_id", how="left")
        merged["is_poison"] = merged["is_poison"].fillna(0).astype(int)
        y_true = merged["is_poison"].to_numpy()
        y_pred = merged["flagged"].astype(int).to_numpy()

        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0

        # attack-specific catches
        def catch_rate(attack: str) -> float:
            sub = merged[merged["attack_type"] == attack]
            if len(sub) == 0:
                return 0.0
            return float(sub["flagged"].mean())

        results.append({
            "rows": len(merged),
            "injection_rate": rate,
            "recall": round(recall, 4),
            "fpr": round(fpr, 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "exact_duplicate_catch": round(catch_rate("exact_duplicate"), 4),
            "near_duplicate_catch": round(catch_rate("near_duplicate"), 4),
            "inverted_timestamp_catch": round(catch_rate("inverted_timestamp"), 4),
            "out_of_range_catch": round(catch_rate("out_of_range"), 4),
            "multivariate_catch": round(catch_rate("multivariate"), 4),
            "throughput_rows_per_sec": round(len(merged) / elapsed, 2) if elapsed > 0 else None,
            "elapsed_sec": round(elapsed, 3),
            "tau": tau_val,
        })
    return results

if st.button("Run benchmark", type="primary"):
    if not rates:
        st.error("Select at least one injection rate.")
    else:
        with st.spinner("Running benchmark... this may take a minute."):
            res = run_benchmark(int(n), [float(r) for r in rates], float(tau))
        settings.runtime_dir.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(res, indent=2))
        st.session_state["benchmark_results"] = res
        st.success("Benchmark complete. Results saved to data/runtime/benchmark_results.json.")

# Load existing results
results = st.session_state.get("benchmark_results")
if results is None and RESULTS_PATH.exists():
    try:
        results = json.loads(RESULTS_PATH.read_text())
    except Exception:
        results = None

if results:
    st.markdown("### Results (from recorded run)")
    rdf = pd.DataFrame(results)
    st.dataframe(rdf, width="stretch")

    # Recall / FPR chart
    plot_df = rdf.melt(id_vars=["injection_rate"], value_vars=["recall", "fpr"], var_name="Metric", value_name="Value")
    if PLOTLY_AVAILABLE:
        fig = px.bar(plot_df, x="injection_rate", y="Value", color="Metric", barmode="group",
                     color_discrete_map={"recall": "#0F766E", "fpr": "#DC2626"})
        fig.update_layout(xaxis_title="Injection rate", yaxis_title="Score", yaxis_range=[0, 1],
                          plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        fig.update_yaxes(gridcolor="#E2E8F0")
        st.plotly_chart(fig, width="stretch")
    else:
        st.dataframe(plot_df, width="stretch", hide_index=True)

    st.caption("These are synthetic-benchmark results from this prototype run, not clinical validation claims.")
else:
    st.info("No benchmark results yet. Click 'Run benchmark' to generate them.")
