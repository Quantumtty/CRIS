"""Enterprise institutional banking dashboard for CRIS credit card fraud screening.

Loads the frozen bundle from models/final/cris_bundle.joblib and reads all
verified metrics, SHAP importances, and QA telemetry directly from results/.
No model training or hardcoded metrics exist in this module.
"""

from __future__ import annotations

from datetime import datetime
import html
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from cris.features import NO_TIME_FEATURES, PCA_FEATURES  # noqa: E402
from cris.predict import load_bundle as _load_bundle_from_disk  # noqa: E402
from cris.predict import predict_transactions, validate_features  # noqa: E402
from reports import build_batch_report_html, build_overview_report_html  # noqa: E402

BUNDLE_PATH = ROOT / "models/final/cris_bundle.joblib"
TEST_METRICS_PATH = ROOT / "results/tables/phase6_final_test.csv"
THRESHOLDS_PATH = ROOT / "results/tables/phase5_thresholds.csv"
SHAP_IMPORTANCE_PATH = ROOT / "results/tables/shap_global_importance.csv"
PR_ROC_PATH = ROOT / "results/figures/phase6_test_pr_roc_curves.png"
CALIBRATION_FIG_PATH = ROOT / "results/figures/phase5_calibration_curves.png"
QA_REPORT_PATH = ROOT / "results/qa/qa_report.json"

PREDICTION_COLUMNS = [
    "risk_score",
    "fraud_probability",
    "risk_tier",
    "flagged",
    "recommendation",
]

REQUIRED_TEST_COLS = {
    "model",
    "calibration",
    "operating_point",
    "threshold",
    "pr_auc",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "tp",
    "fp",
    "fn",
    "tn",
    "alert_rate_pct",
}

MAX_PREVIEW_ROWS = 500
DISPOSITIONS = ["Pending", "Confirmed Fraud", "False Positive", "Escalated"]

DESIGN_CSS = """
<style>
  :root {
    --bg-canvas: #F6F8FB;
    --bg-card: #FFFFFF;
    --bg-recessed: #F1F5F9;
    --ink-primary: #0F172A;
    --ink-secondary: #475569;
    --ink-muted: #64748B;
    --border-hairline: #E2E8F0;
    --border-strong: #CBD5E1;
    --accent: #1D4ED8;
    --accent-hover: #1E40AF;
    --accent-tint: #EFF6FF;
    --accent-border: #BFDBFE;
    --pass-ink: #065F46;
    --pass-bg: #ECFDF5;
    --pass-border: #A7F3D0;
    --fail-ink: #991B1B;
    --fail-bg: #FEF2F2;
    --fail-border: #FECACA;
    --warn-ink: #92400E;
    --warn-bg: #FFFBEB;
    --warn-border: #FDE68A;
    --font-ui: "Inter", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
  }

  html, body, [class*="css"] { font-family: var(--font-ui); color: var(--ink-primary); }
  .stApp { background-color: var(--bg-canvas); }
  section[data-testid="stSidebar"] { background-color: var(--bg-card); border-right: 1px solid var(--border-hairline); }
  .block-container { padding-top: 1.0rem; padding-bottom: 2.2rem; max-width: 1400px; }

  #MainMenu, footer, [data-testid="stDecoration"], div[data-testid="stToolbar"] {
    display: none !important;
    visibility: hidden !important;
  }
  header[data-testid="stHeader"] { background: transparent; height: 0.4rem; }

  ::-webkit-scrollbar { width: 8px; height: 8px; }
  ::-webkit-scrollbar-track { background: var(--bg-canvas); }
  ::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 4px; }

  .utility-bar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0.65rem 0 0.8rem 0; border-bottom: 1px solid var(--border-hairline); margin-bottom: 0.85rem;
  }
  .brand-cluster { display: flex; align-items: center; gap: 0.7rem; }
  .brand-name { font-size: 1.05rem; font-weight: 700; color: var(--ink-primary); letter-spacing: -0.015em; }
  .brand-sub { font-size: 0.78rem; color: var(--ink-muted); margin-left: 0.4rem; padding-left: 0.55rem; border-left: 1px solid var(--border-strong); }
  .chip-group { display: flex; align-items: center; gap: 0.45rem; flex-wrap: wrap; }
  .meta-chip {
    display: inline-flex; align-items: center; padding: 0.22rem 0.6rem; border-radius: 6px;
    font-family: var(--font-mono); font-size: 0.73rem; font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap;
  }
  .chip-accent { color: var(--accent); background: var(--accent-tint); border: 1px solid var(--accent-border); }
  .chip-pass { color: var(--pass-ink); background: var(--pass-bg); border: 1px solid var(--pass-border); }
  .chip-fail { color: var(--fail-ink); background: var(--fail-bg); border: 1px solid var(--fail-border); }
  .chip-warn { color: var(--warn-ink); background: var(--warn-bg); border: 1px solid var(--warn-border); }
  .chip-neutral { color: var(--ink-secondary); background: var(--bg-recessed); border: 1px solid var(--border-hairline); }

  div[data-testid="stMetric"] {
    background: var(--bg-card); border: 1px solid var(--border-hairline); border-radius: 10px; padding: 0.85rem 1rem;
  }
  div[data-testid="stMetricLabel"] {
    color: var(--ink-muted) !important; font-size: 0.72rem !important; font-weight: 600 !important;
    text-transform: uppercase !important; letter-spacing: 0.04em !important;
  }
  div[data-testid="stMetricValue"] {
    color: var(--ink-primary) !important; font-family: var(--font-mono) !important;
    font-size: 1.4rem !important; font-weight: 700 !important; font-variant-numeric: tabular-nums !important;
  }

  .card { background: var(--bg-card); border: 1px solid var(--border-hairline); border-radius: 10px; padding: 1rem 1.15rem; margin-bottom: 0.75rem; }
  .context-strip {
    background: var(--bg-recessed); border: 1px solid var(--border-hairline); border-left: 3px solid var(--accent);
    border-radius: 8px; padding: 0.6rem 0.9rem; margin: 0.6rem 0 0.95rem 0; font-size: 0.82rem; color: var(--ink-secondary);
  }
  .pipeline-strip {
    display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; background: var(--bg-card);
    border: 1px solid var(--border-hairline); border-radius: 8px; padding: 0.65rem 0.95rem;
    margin-top: 0.9rem; font-family: var(--font-mono); font-size: 0.76rem; color: var(--ink-secondary);
  }
  .pipeline-step { background: var(--bg-recessed); border: 1px solid var(--border-hairline); border-radius: 6px; padding: 0.22rem 0.6rem; color: var(--ink-primary); font-weight: 600; }
  .empty-state { background: var(--bg-card); border: 1px dashed var(--border-strong); border-radius: 10px; padding: 2rem 1.25rem; text-align: center; color: var(--ink-muted); font-size: 0.88rem; }
  .stat-tile { background: var(--bg-recessed); border: 1px solid var(--border-hairline); border-radius: 8px; padding: 0.6rem 0.75rem; }
  .stat-tile-label { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-muted); font-weight: 600; }
  .stat-tile-value { font-family: var(--font-mono); font-size: 0.95rem; font-weight: 700; color: var(--ink-primary); font-variant-numeric: tabular-nums; margin-top: 0.15rem; }
  .qa-card { background: var(--bg-card); border: 1px solid var(--border-hairline); border-radius: 8px; padding: 0.7rem 0.9rem; margin-bottom: 0.55rem; display: flex; align-items: flex-start; justify-content: space-between; gap: 0.65rem; }

  button[data-baseweb="tab"] { background: transparent !important; padding: 0.55rem 0.9rem !important; font-size: 0.87rem !important; font-weight: 500 !important; color: var(--ink-muted) !important; }
  button[data-baseweb="tab"]:hover { color: var(--ink-primary) !important; }
  button[data-baseweb="tab"][aria-selected="true"] { color: var(--accent) !important; font-weight: 600 !important; }
  div[data-baseweb="tab-highlight"] { background-color: var(--accent) !important; height: 2px !important; }

  div.stButton > button[kind="primary"] { background-color: var(--accent); border-color: var(--accent); color: #FFFFFF; font-weight: 600; border-radius: 8px; }
  div.stButton > button[kind="primary"]:hover { background-color: var(--accent-hover); border-color: var(--accent-hover); }
  div.stButton > button[kind="secondary"] { background-color: var(--bg-card); border: 1px solid var(--border-strong); color: var(--ink-primary); font-weight: 500; border-radius: 8px; }
  div.stNumberInput input:focus, div.stTextInput input:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.12) !important; }
</style>
"""


@st.cache_resource
def load_bundle() -> dict[str, Any]:
    """Load and cache the frozen model bundle."""
    return _load_bundle_from_disk(BUNDLE_PATH)


@st.cache_resource
def get_cached_shap_explainer(_bundle: dict[str, Any]) -> shap.TreeExplainer:
    """Create and cache the SHAP TreeExplainer for the XGBoost base learner."""
    xgb_clf = _bundle["base_models"]["xgboost_tuned"].named_steps["clf"]
    return shap.TreeExplainer(xgb_clf)


@st.cache_data
def load_csv_cached(path_str: str) -> pd.DataFrame:
    """Load and cache a CSV file from results/."""
    return pd.read_csv(path_str)


@st.cache_data
def load_json_cached(path_str: str) -> dict[str, Any]:
    """Load and cache a JSON file from results/."""
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def explain_row_cached(row_df: pd.DataFrame, bundle: dict[str, Any], top_k: int = 12) -> pd.DataFrame:
    """Compute top_k SHAP contributions using the cached TreeExplainer."""
    feature_cols = bundle.get("feature_columns", NO_TIME_FEATURES)
    X = validate_features(row_df, feature_cols)
    xgb_pipe = bundle["base_models"]["xgboost_tuned"]
    X_tx = xgb_pipe.named_steps["pre"].transform(X)
    explainer = get_cached_shap_explainer(bundle)
    vals = np.asarray(explainer.shap_values(X_tx)).reshape(-1)
    return (
        pd.DataFrame({
            "feature": feature_cols,
            "value": X.iloc[0].to_numpy(dtype=float),
            "shap_value": vals,
            "abs_shap": np.abs(vals),
        })
        .sort_values("abs_shap", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )


def _sync_slider_to_preset(preset_map: dict[str, tuple[float, str]]) -> None:
    st.session_state["slider_thr"] = preset_map[st.session_state["mode_selector"]][0]


def render_sidebar(bundle: dict[str, Any]) -> tuple[float, str, float, str]:
    """Render sidebar control rail and return active threshold, key, preset, and short label."""
    thr_high = float(bundle["threshold_max_f1"])
    thr_low = float(bundle["threshold_low_burden"])
    options = {
        f"Balanced F1 · {thr_high:.2f}": (thr_high, "max_f1"),
        f"Low Burden · {thr_low:.2f}": (thr_low, "low_burden_fp_le_10"),
    }
    option_labels = list(options.keys())

    if "mode_selector" not in st.session_state:
        st.session_state["mode_selector"] = option_labels[0]
    if "slider_thr" not in st.session_state:
        st.session_state["slider_thr"] = thr_high

    with st.sidebar:
        st.markdown("**Model Metadata**")
        st.markdown(
            f'<div class="card" style="padding:0.75rem 0.9rem; font-size:0.8rem; color:#475569;">'
            f'<div><strong style="color:#0F172A;">{html.escape(str(bundle["model_name"]))}</strong></div>'
            f'<div>Calibration: Platt sigmoid</div>'
            f'<div>Dataset: 283,726 deduplicated rows</div>'
            f'<div>Version: v{html.escape(str(bundle["version"]))}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("**Operating Mode**")
        mode_label = st.radio(
            "Operating Mode",
            option_labels,
            key="mode_selector",
            on_change=_sync_slider_to_preset,
            args=(options,),
            label_visibility="collapsed",
        )
        preset_thr, op_key = options[mode_label]
        short_preset = f"max_f1 · {thr_high:.2f}" if op_key == "max_f1" else f"low_burden · {thr_low:.2f}"

        threshold = st.slider(
            "Live alert threshold",
            min_value=0.01,
            max_value=0.99,
            step=0.01,
            key="slider_thr",
        )
        if st.button("Reset to Preset", width="stretch"):
            st.session_state["slider_thr"] = preset_thr
            st.rerun()

        st.caption("Higher cutoff = fewer false alarms, more missed fraud.")

    return float(threshold), op_key, preset_thr, short_preset


def _make_confusion_heatmap(tp: int, fp: int, fn: int, tn: int) -> go.Figure:
    legit_total = tn + fp
    fraud_total = fn + tp
    z = [
        [tn / legit_total if legit_total else 0, fp / legit_total if legit_total else 0],
        [fn / fraud_total if fraud_total else 0, tp / fraud_total if fraud_total else 0],
    ]
    text = [
        [f"TN<br><b>{tn:,}</b><br>{100*tn/legit_total:.2f}%", f"FP<br><b>{fp:,}</b><br>{100*fp/legit_total:.2f}%"],
        [f"FN<br><b>{fn:,}</b><br>{100*fn/fraud_total:.1f}%", f"TP<br><b>{tp:,}</b><br>{100*tp/fraud_total:.1f}%"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Legit", "Predicted Fraud"],
            y=["Actual Legit", "Actual Fraud"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 13, "color": "#0F172A"},
            colorscale=[[0.0, "#F1F5F9"], [0.45, "#BFDBFE"], [1.0, "#1D4ED8"]],
            showscale=False,
        )
    )
    fig.update_layout(
        template="plotly_white",
        title="Confusion Matrix (Counts & Row %)",
        height=360,
        margin=dict(l=20, r=20, t=46, b=20),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def render_overview_tab(model_name: str, version: str, op_key: str, short_preset: str, threshold: float) -> None:
    """Render executive risk summary with sealed test KPIs and HTML report export."""
    try:
        if not TEST_METRICS_PATH.exists():
            raise FileNotFoundError(f"Missing metrics file: {TEST_METRICS_PATH}")
        df_metrics = load_csv_cached(str(TEST_METRICS_PATH))
        missing = REQUIRED_TEST_COLS - set(df_metrics.columns)
        if missing:
            raise KeyError(f"Missing columns: {sorted(missing)}")
        primary = df_metrics[(df_metrics["model"] == model_name) & (df_metrics["operating_point"] == op_key)]
        if primary.empty:
            raise ValueError("Selected operating point not found in sealed test results.")
    except (FileNotFoundError, KeyError, ValueError, OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        st.error(f"Could not load Overview metrics: {exc}")
        return

    r = primary.iloc[0]
    total_tx = int(r["tn"] + r["fp"] + r["fn"] + r["tp"])

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("PR-AUC", f"{r['pr_auc']:.4f}", help="Primary metric on imbalanced fraud data")
    k2.metric("Precision", f"{100.0 * r['precision']:.1f}%", help="Share of alerts that are true fraud")
    k3.metric("Recall", f"{100.0 * r['recall']:.1f}%", help="Share of actual frauds detected")
    k4.metric("False Alarms", f"{int(r['fp'])} / {total_tx:,}", help="Legitimate transactions flagged")
    k5.metric("F1 Score", f"{r['f1']:.4f}", help="Harmonic mean of precision and recall")

    st.markdown(
        f'<div class="context-strip">'
        f"Sealed chronological test evaluation ({total_tx:,} transactions, {int(r['tp'] + r['fn'])} fraud). "
        f"Overview metrics reflect frozen preset <strong>{short_preset}</strong>; "
        f"the live sidebar slider drives Single Check, Policy Lab, and Batch CSV."
        f"</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(_make_confusion_heatmap(int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["tn"])), width="stretch")
    with right:
        if PR_ROC_PATH.exists():
            st.markdown('<div class="card" style="padding:0.65rem;">', unsafe_allow_html=True)
            st.image(str(PR_ROC_PATH), caption="Sealed Test Precision-Recall & ROC Curves", width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

    comp = df_metrics[df_metrics["operating_point"].isin(["max_f1", "default_0.50"])].copy()
    comp_report = comp.sort_values(["pr_auc", "f1"], ascending=False)
    html_report = build_overview_report_html(model_name, version, float(r["threshold"]), r.to_dict(), comp_report)

    hdr_c, btn_c = st.columns([3.0, 1.0])
    hdr_c.markdown("#### Model Benchmark Comparison")
    btn_c.download_button(
        "Download Report (HTML)",
        data=html_report.encode("utf-8"),
        file_name="cris_executive_summary.html",
        mime="text/html",
        width="stretch",
    )

    comp["precision_pct"] = comp["precision"] * 100.0
    comp["recall_pct"] = comp["recall"] * 100.0
    display_cols = ["model", "calibration", "operating_point", "threshold", "pr_auc", "roc_auc", "precision_pct", "recall_pct", "f1", "fp", "alert_rate_pct"]
    comp = comp[display_cols].sort_values(["pr_auc", "f1"], ascending=False)

    def _highlight_winner(row: pd.Series) -> list[str]:
        return ["background-color: #EFF6FF"] * len(row) if row["model"] == model_name else [""] * len(row)

    st.dataframe(
        comp.style.apply(_highlight_winner, axis=1),
        width="stretch",
        hide_index=True,
        column_config={
            "threshold": st.column_config.NumberColumn("Threshold", format="%.2f"),
            "pr_auc": st.column_config.ProgressColumn("PR-AUC", min_value=0.0, max_value=1.0, format="%.4f"),
            "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
            "precision_pct": st.column_config.NumberColumn("Precision", format="%.1f%%"),
            "recall_pct": st.column_config.NumberColumn("Recall", format="%.1f%%"),
            "f1": st.column_config.NumberColumn("F1", format="%.4f"),
            "fp": st.column_config.NumberColumn("FP", format="%d"),
            "alert_rate_pct": st.column_config.NumberColumn("Alert Rate", format="%.3f%%"),
        },
    )

    st.markdown(
        '<div class="pipeline-strip">'
        '<span class="pipeline-step">283,726 Raw Dedup</span> → '
        '<span class="pipeline-step">70% Train</span> → '
        '<span class="pipeline-step">15% Val · Calibrate</span> → '
        '<span class="pipeline-step">15% Sealed Test</span>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_policy_lab_tab(model_name: str, threshold: float) -> None:
    """Render interactive threshold trade-off chart and operational cost simulator."""
    try:
        if not THRESHOLDS_PATH.exists():
            raise FileNotFoundError(f"Missing threshold table: {THRESHOLDS_PATH}")
        thr_df = load_csv_cached(str(THRESHOLDS_PATH))
        model_df = thr_df[thr_df["model"] == model_name].sort_values("threshold").copy()
        if model_df.empty:
            raise ValueError(f"No threshold operating points found for {model_name}.")
    except (FileNotFoundError, KeyError, ValueError, OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        st.error(f"Could not load Policy Lab data: {exc}")
        return

    st.markdown(
        '<div class="context-strip">'
        "Interactive policy stress-test using saved validation operating points for "
        f"<strong>{model_name}</strong>. Values below are illustrative projections from sealed benchmark rates."
        "</div>",
        unsafe_allow_html=True,
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=model_df["threshold"], y=model_df["precision"], mode="lines+markers", name="Precision", line=dict(color="#1D4ED8", width=2.5)))
    fig.add_trace(go.Scatter(x=model_df["threshold"], y=model_df["recall"], mode="lines+markers", name="Recall", line=dict(color="#059669", width=2.5)))
    fig.add_trace(go.Scatter(x=model_df["threshold"], y=model_df["f1"], mode="lines+markers", name="F1 Score", line=dict(color="#92400E", width=2.5, dash="dot")))
    fig.add_vline(x=threshold, line_width=2, line_dash="dash", line_color="#DC2626", annotation_text=f"Live Cutoff {threshold:.2f}", annotation_font_color="#991B1B")
    fig.update_layout(
        template="plotly_white",
        title="Precision, Recall & F1 vs. Operating Threshold (Saved Validation Operating Points)",
        xaxis_title="Threshold",
        yaxis_title="Score (0–1)",
        yaxis=dict(range=[0, 1.05], gridcolor="#E2E8F0"),
        xaxis=dict(range=[0, 1.0], gridcolor="#E2E8F0"),
        height=350,
        margin=dict(l=20, r=20, t=46, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
    )
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Estimated Operational Impact Calculator")
    c1, c2, c3 = st.columns(3)
    daily_vol = c1.number_input("Daily transaction volume", min_value=100, max_value=5_000_000, value=50_000, step=1_000)
    review_cost = c2.number_input("Cost per manual review ($)", min_value=0.0, max_value=500.0, value=4.50, step=0.50, format="%.2f")
    fraud_loss = c3.number_input("Avg loss per missed fraud ($)", min_value=1.0, max_value=50_000.0, value=120.00, step=10.0, format="%.2f")

    nearest_idx = (model_df["threshold"] - threshold).abs().idxmin()
    nearest = model_df.loc[nearest_idx]
    val_total = float(nearest["tp"] + nearest["fp"] + nearest["fn"] + nearest["tn"])
    fraud_rate = float(nearest["tp"] + nearest["fn"]) / val_total if val_total else 0.0
    alert_rate = float(nearest["alert_rate_pct"]) / 100.0
    recall = float(nearest["recall"])

    proj_alerts = daily_vol * alert_rate
    proj_frauds = daily_vol * fraud_rate
    proj_caught = proj_frauds * recall
    proj_missed = max(proj_frauds - proj_caught, 0.0)
    daily_review_cost = proj_alerts * review_cost
    daily_fraud_loss = proj_missed * fraud_loss
    net_exposure = daily_review_cost + daily_fraud_loss

    st.caption(
        f"Matched nearest saved operating point: `{nearest['operating_point']}` "
        f"(threshold `{float(nearest['threshold']):.2f}`, recall `{100*recall:.1f}%`, alert rate `{100*alert_rate:.3f}%`)."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Projected Daily Alerts", f"{proj_alerts:,.1f}")
    m2.metric("Review Cost / Day", f"${daily_review_cost:,.2f}")
    m3.metric("Caught / Missed Fraud", f"{proj_caught:.1f} / {proj_missed:.1f}")
    m4.metric("Net Est. Exposure / Day", f"${net_exposure:,.2f}")


def _make_linear_gauge(prob: float, threshold: float, flagged: bool) -> go.Figure:
    bar_color = "#DC2626" if flagged else "#059669"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100.0,
            number={"suffix": "%", "font": {"size": 28, "color": "#0F172A"}},
            gauge={
                "shape": "bullet",
                "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.45},
                "bgcolor": "#F1F5F9",
                "steps": [
                    {"range": [0, threshold * 100.0], "color": "#ECFDF5"},
                    {"range": [threshold * 100.0, 100], "color": "#FEF2F2"},
                ],
                "threshold": {"line": {"color": "#1D4ED8", "width": 3}, "thickness": 0.85, "value": threshold * 100.0},
            },
        )
    )
    fig.update_layout(template="plotly_white", height=110, margin=dict(l=18, r=24, t=16, b=20), paper_bgcolor="#FFFFFF", font=dict(color="#0F172A"))
    return fig


def _make_shap_bar(contrib: pd.DataFrame, title: str) -> go.Figure:
    plot_df = contrib.sort_values("shap_value", ascending=True)
    colors = ["#DC2626" if v > 0 else "#059669" for v in plot_df["shap_value"]]
    fig = go.Figure(
        go.Bar(
            x=plot_df["shap_value"],
            y=plot_df["feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in plot_df["shap_value"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>SHAP: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        title=title,
        xaxis_title="SHAP Contribution (red pushes toward fraud, green toward legitimate)",
        height=350,
        margin=dict(l=15, r=45, t=44, b=34),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        xaxis=dict(gridcolor="#E2E8F0"),
    )
    return fig


def _apply_preset(values: dict[str, float]) -> None:
    for col in NO_TIME_FEATURES:
        st.session_state[f"tx_in_{col}"] = float(values.get(col, 0.0))


def _reset_what_if_deltas() -> None:
    for key in list(st.session_state.keys()):
        if key.startswith("wi_delta_"):
            st.session_state.pop(key, None)


def _append_case_history(values: dict[str, float], prob: float, threshold: float, flagged: bool, top_driver: str) -> None:
    history = st.session_state.setdefault("case_history", [])
    seq = int(st.session_state.get("next_case_num", 1))
    st.session_state["next_case_num"] = seq + 1
    case_id = f"TX-{seq:04d}"
    history.insert(0, {
        "case_id": case_id,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "amount": float(values.get("Amount", 0.0)),
        "probability": float(prob),
        "cutoff": float(threshold),
        "verdict": "FLAGGED" if flagged else "CLEAR",
        "top_driver": top_driver,
        "disposition": "Pending",
        "raw_values": dict(values),
    })


def render_single_check_tab(bundle: dict[str, Any], threshold: float, preset_thr: float) -> None:
    """Render analyst case screening, local SHAP, What-If explorer, and session audit log."""
    for col in NO_TIME_FEATURES:
        st.session_state.setdefault(f"tx_in_{col}", 0.0)

    in_col, res_col = st.columns([1.15, 0.85])
    with in_col:
        st.markdown("#### Input Workbench")
        a1, a2, a3 = st.columns(3)
        if a1.button("Load Legit Sample", width="stretch"):
            _apply_preset(bundle["sample_legit"])
            st.rerun()
        if a2.button("Load Fraud-Like Sample", width="stretch"):
            _apply_preset(bundle["sample_fraud"])
            st.rerun()
        if a3.button("Clear Inputs", width="stretch"):
            _apply_preset({})
            _reset_what_if_deltas()
            st.session_state.pop("last_single_result", None)
            st.rerun()

        c_amt, c_time = st.columns(2)
        c_amt.number_input("Amount ($)", format="%.2f", key="tx_in_Amount")
        c_time.number_input("Time (sec, excluded from model)", value=0.0, format="%.0f", disabled=True, key="tx_in_Time_disabled")

        nonzero_pca = sum(1 for feat in PCA_FEATURES if abs(float(st.session_state[f"tx_in_{feat}"])) > 1e-12)
        with st.expander(f"PCA Features (V1 to V28) · {nonzero_pca} non-zero", expanded=False):
            cols = st.columns(4)
            for idx, feat in enumerate(PCA_FEATURES):
                cols[idx % 4].number_input(feat, format="%.4f", key=f"tx_in_{feat}")

        screen_clicked = st.button("Screen Transaction", type="primary", width="stretch")

    if screen_clicked:
        values = {col: float(st.session_state[f"tx_in_{col}"]) for col in NO_TIME_FEATURES}
        row_df = pd.DataFrame([values])[NO_TIME_FEATURES]
        try:
            with st.spinner("Screening transaction..."):
                res = predict_transactions(row_df, bundle=bundle, threshold=threshold).iloc[0]
                contrib = explain_row_cached(row_df, bundle=bundle, top_k=12)
            prob = float(res["fraud_probability"])
            flagged = prob >= threshold
            top_driver = str(contrib.iloc[0]["feature"]) if not contrib.empty else "n/a"
            st.session_state["last_single_result"] = (res.to_dict(), contrib, values)
            _reset_what_if_deltas()
            _append_case_history(values, prob, threshold, flagged, top_driver)
        except Exception as exc:
            st.error(f"Screening error: {exc}")

    with res_col:
        st.markdown("#### Live Risk Decision")
        saved = st.session_state.get("last_single_result")
        if saved is None:
            st.markdown(
                '<div class="empty-state">'
                '<div style="font-weight:600; color:#334155; margin-bottom:0.2rem;">Ready to screen</div>'
                '<div>Load a sample preset or enter transaction values, then click Screen Transaction.</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            res_dict, _, _ = saved
            prob = float(res_dict["fraud_probability"])
            flagged = prob >= threshold
            margin = prob - threshold
            margin_label = f"{margin:+.4f} above" if margin >= 0 else f"{margin:+.4f} below"
            chip_cls = "chip-fail" if flagged else "chip-pass"
            badge_text = "FLAGGED" if flagged else "CLEAR"
            is_custom_thr = abs(threshold - preset_thr) > 1e-6
            band_html = (
                ""
                if is_custom_thr
                else f'<div style="font-size:0.78rem; color:#64748B; margin-top:0.45rem;">'
                     f'Preset Reference Band (frozen 0.03 / 0.37): <strong>{html.escape(str(res_dict["risk_tier"]))}</strong></div>'
            )

            st.markdown(
                f'<div class="card" style="padding:0.85rem 1rem 0.5rem 1rem;">'
                f'<div style="display:flex; align-items:center; justify-content:space-between;">'
                f'<span style="font-size:0.88rem; font-weight:600; color:#0F172A;">Decision Verdict</span>'
                f'<span class="meta-chip {chip_cls}">{badge_text}</span>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(_make_linear_gauge(prob, threshold, flagged), width="stretch")

            t1, t2, t3 = st.columns(3)
            t1.markdown(f'<div class="stat-tile"><div class="stat-tile-label">Calibrated Prob</div><div class="stat-tile-value">{prob:.6f}</div></div>', unsafe_allow_html=True)
            t2.markdown(f'<div class="stat-tile"><div class="stat-tile-label">Active Cutoff</div><div class="stat-tile-value">{threshold:.2f}</div></div>', unsafe_allow_html=True)
            t3.markdown(f'<div class="stat-tile"><div class="stat-tile-label">Margin vs Cutoff</div><div class="stat-tile-value">{margin_label}</div></div>', unsafe_allow_html=True)
            st.markdown(
                f'<div style="font-size:0.83rem; color:#475569; margin-top:0.5rem;">'
                f'{"Flag for manual analyst review" if flagged else "No action required (routine monitoring)"}{band_html}</div>',
                unsafe_allow_html=True,
            )

    saved = st.session_state.get("last_single_result")
    if saved is not None:
        res_dict, contrib, base_values = saved
        st.plotly_chart(_make_shap_bar(contrib, "Local SHAP Feature Drivers (Top 12, XGBoost Base Learner)"), width="stretch")

        # Live What-If Sensitivity Explorer
        with st.expander("What-If Sensitivity Explorer (Top 3 Drivers + Amount)", expanded=False):
            top3 = [str(f) for f in contrib["feature"].head(3).tolist() if f != "Amount"]
            if len(top3) < 3:
                top3 = [str(f) for f in contrib["feature"].tolist() if f != "Amount"][:3]
            wi_feats = top3 + ["Amount"]
            wi_cols = st.columns(len(wi_feats))
            deltas: dict[str, float] = {}
            for col_ui, feat in zip(wi_cols, wi_feats):
                if feat == "Amount":
                    deltas[feat] = col_ui.number_input("Δ Amount ($)", value=0.0, step=10.0, key="wi_delta_Amount")
                else:
                    deltas[feat] = col_ui.slider(f"Δ {feat}", min_value=-3.0, max_value=3.0, value=0.0, step=0.25, key=f"wi_delta_{feat}")

            b_eval, b_reset = st.columns([1.5, 1.0])
            if b_reset.button("Reset to Original", key="wi_reset"):
                for feat in wi_feats:
                    st.session_state[f"wi_delta_{feat}"] = 0.0
                st.rerun()

            if b_eval.button("Run What-If Stress Test", type="primary", key="wi_run"):
                mod_vals = dict(base_values)
                for feat, d in deltas.items():
                    mod_vals[feat] = max(0.0, mod_vals[feat] + d) if feat == "Amount" else mod_vals[feat] + d
                mod_df = pd.DataFrame([mod_vals])[NO_TIME_FEATURES]
                mod_prob = float(predict_transactions(mod_df, bundle=bundle, threshold=threshold).iloc[0]["fraud_probability"])
                base_prob = float(res_dict["fraud_probability"])
                base_flag = base_prob >= threshold
                mod_flag = mod_prob >= threshold
                flip_text = f"FLIPPED: {'FLAGGED' if base_flag else 'CLEAR'} → {'FLAGGED' if mod_flag else 'CLEAR'}" if base_flag != mod_flag else "Decision unchanged"
                w1, w2, w3 = st.columns(3)
                w1.metric("Baseline Prob", f"{base_prob:.4f}")
                w2.metric("Perturbed Prob", f"{mod_prob:.4f}", delta=f"{(mod_prob - base_prob) * 100:+.2f} pp")
                w3.metric("Decision Impact", flip_text)

    # Session-persistent Case History & Analyst Audit Trail
    history = st.session_state.get("case_history", [])
    if history:
        st.markdown("#### Recent Screening Log (Session Audit Trail)")
        h_df = pd.DataFrame([
            {
                "case_id": h["case_id"],
                "timestamp": h["timestamp"],
                "amount": h["amount"],
                "probability": h["probability"],
                "cutoff": h["cutoff"],
                "verdict": h["verdict"],
                "top_driver": h["top_driver"],
                "disposition": h["disposition"],
            }
            for h in history
        ])
        edited = st.data_editor(
            h_df,
            width="stretch",
            hide_index=True,
            disabled=["case_id", "timestamp", "amount", "probability", "cutoff", "verdict", "top_driver"],
            column_config={
                "probability": st.column_config.NumberColumn("Prob", format="%.4f"),
                "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
                "disposition": st.column_config.SelectboxColumn("Disposition", options=DISPOSITIONS),
            },
            key="audit_editor",
        )
        if len(edited) == len(history):
            for i, disp in enumerate(edited["disposition"].tolist()):
                history[i]["disposition"] = disp

        hc1, hc2, hc3, hc4 = st.columns([1.4, 1.0, 1.2, 1.0])
        selected_case = hc1.selectbox("Reload case", [h["case_id"] for h in history], label_visibility="collapsed")
        if hc2.button("Load Back into Workbench", width="stretch"):
            match = next((h for h in history if h["case_id"] == selected_case), None)
            if match:
                _apply_preset(match["raw_values"])
                st.rerun()
        hc3.download_button(
            "Export Audit Log (CSV)",
            data=edited.to_csv(index=False).encode("utf-8"),
            file_name="cris_session_audit_log.csv",
            mime="text/csv",
            width="stretch",
        )
        if hc4.button("Clear Session Log", width="stretch"):
            st.session_state["case_history"] = []
            st.rerun()


def _auto_map_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Auto-map case-insensitive required columns while preserving extra ID columns."""
    lower_map = {c.strip().lower(): c for c in df.columns}
    rename_map: dict[str, str] = {}
    missing: list[str] = []
    for req in NO_TIME_FEATURES:
        if req in df.columns:
            continue
        match = lower_map.get(req.lower())
        if match is not None:
            rename_map[match] = req
        else:
            missing.append(req)
    mapped_df = df.rename(columns=rename_map) if rename_map else df
    mapped_notes = [f"{src} → {dst}" for src, dst in rename_map.items()]
    return mapped_df, missing, mapped_notes


def render_batch_tab(bundle: dict[str, Any], threshold: float, preset_thr: float) -> None:
    """Render analyst-grade batch CSV triage queue with auto-mapping and exports."""
    sample_template = pd.DataFrame([bundle["sample_legit"], bundle["sample_fraud"]])[NO_TIME_FEATURES]
    c_up, c_dl = st.columns([3.0, 1.0])
    with c_up:
        uploaded = st.file_uploader("Upload CSV (V1 to V28 and Amount)", type=["csv"], label_visibility="collapsed")
    with c_dl:
        st.download_button(
            "Download Template CSV",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="cris_sample_template.csv",
            mime="text/csv",
            width="stretch",
        )

    if uploaded is None:
        st.markdown(
            '<div class="empty-state">'
            '<div style="font-weight:600; color:#334155; margin-bottom:0.35rem;">Batch Screening Queue</div>'
            '<div>1. Download sample CSV &nbsp;→&nbsp; 2. Upload batch file &nbsp;→&nbsp; 3. Review & export flagged queue</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    try:
        raw_df = pd.read_csv(uploaded)
        mapped_df, missing, mapped_notes = _auto_map_columns(raw_df)
        if missing:
            st.error(f"Missing required columns after auto-mapping: {missing}")
            return
        if mapped_notes:
            st.info(f"Auto-mapped columns: {', '.join(mapped_notes)}")

        with st.spinner("Screening batch transactions..."):
            t0 = time.perf_counter()
            scored = predict_transactions(mapped_df, bundle=bundle, threshold=threshold)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        st.error(f"Could not score CSV: {exc}")
        return

    pred_cols = ["risk_score", "fraud_probability", "flagged", "recommendation"]
    if abs(threshold - preset_thr) <= 1e-6:
        pred_cols.insert(2, "risk_tier")

    other_cols = [c for c in mapped_df.columns if c not in PREDICTION_COLUMNS]
    ordered_other = (["Amount"] + [c for c in other_cols if c != "Amount"]) if "Amount" in other_cols else other_cols
    combined = pd.concat([scored[pred_cols].reset_index(drop=True), mapped_df[ordered_other].reset_index(drop=True)], axis=1)
    id_col = "source_row_idx" if "row_id" in combined.columns else "row_id"
    combined.insert(0, id_col, range(len(combined)))

    total = len(combined)
    flagged_count = int(combined["flagged"].sum())
    high_risk_df = combined[combined["fraud_probability"] >= 0.80]
    rps = (total / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Screened", f"{total:,}")
    k2.metric("Flagged", f"{flagged_count:,}")
    k3.metric("Alert Rate", f"{100.0 * flagged_count / total:.3f}%" if total else "0.000%")
    k4.metric("Scoring Time", f"{elapsed_ms:.1f} ms")
    k5.metric("Throughput", f"{rps:,.0f} rows/s")

    # Score bucket summary strip
    p = combined["fraud_probability"]
    b_low = int((p < 0.05).sum())
    b_watch = int(((p >= 0.05) & (p < 0.37)).sum())
    b_elev = int(((p >= 0.37) & (p < 0.80)).sum())
    b_crit = int((p >= 0.80).sum())
    st.markdown(
        f'<div class="pipeline-strip">'
        f'<span class="meta-chip chip-pass">0.00–0.05 Low: {b_low:,}</span>'
        f'<span class="meta-chip chip-neutral">0.05–0.37 Watch: {b_watch:,}</span>'
        f'<span class="meta-chip chip-warn">0.37–0.80 Elevated: {b_elev:,}</span>'
        f'<span class="meta-chip chip-fail">0.80–1.00 Critical: {b_crit:,}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    top_flagged = combined[combined["flagged"]].sort_values("fraud_probability", ascending=False)
    if id_col != "row_id":
        top_flagged = top_flagged.rename(columns={id_col: "row_id"})
    batch_html = build_batch_report_html(
        bundle["model_name"], bundle["version"], threshold, total, flagged_count, b_crit, elapsed_ms, top_flagged,
        source_name=getattr(uploaded, "name", ""),
    )

    e1, e2, e3 = st.columns(3)
    e1.download_button("Export All Scored CSV", data=combined.to_csv(index=False).encode("utf-8"), file_name="cris_scored_transactions.csv", mime="text/csv", type="primary", width="stretch")
    e2.download_button(f"Export High-Risk Only (≥0.80) CSV ({len(high_risk_df)})", data=high_risk_df.to_csv(index=False).encode("utf-8"), file_name="cris_high_risk_transactions.csv", mime="text/csv", width="stretch")
    e3.download_button("Download Report (HTML)", data=batch_html.encode("utf-8"), file_name="cris_batch_report.html", mime="text/html", width="stretch")

    h_col, t_col = st.columns([1.2, 1.0])
    with h_col:
        log_y = st.checkbox("Log scale (y-axis)", value=False)
        hist_fig = go.Figure(data=go.Histogram(x=combined["fraud_probability"], nbinsx=30, marker_color="#1D4ED8", opacity=0.85))
        hist_fig.add_vline(x=threshold, line_width=2, line_dash="dash", line_color="#DC2626", annotation_text=f"Cutoff {threshold:.2f} ({flagged_count} flagged)", annotation_font_color="#991B1B")
        hist_fig.update_layout(
            template="plotly_white", title="Score Distribution", xaxis_title="Calibrated P(fraud)", yaxis_title="Count",
            yaxis_type="log" if log_y else "linear", height=290, margin=dict(l=20, r=20, t=42, b=30),
            paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#0F172A"),
            xaxis=dict(gridcolor="#E2E8F0"), yaxis=dict(gridcolor="#E2E8F0"),
        )
        st.plotly_chart(hist_fig, width="stretch")

    with t_col:
        st.markdown("#### Top 5 Highest-Risk Transactions")
        top5 = combined.sort_values("fraud_probability", ascending=False).head(5)
        t5_cols = [id_col, "fraud_probability", "flagged"] + (["Amount"] if "Amount" in top5.columns else [])
        st.dataframe(
            top5[t5_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "fraud_probability": st.column_config.ProgressColumn("Prob", min_value=0.0, max_value=1.0, format="%.4f"),
                "Amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            },
        )
        if not top5.empty and st.button("Send Top Case to Single Check", width="stretch"):
            top_idx = int(top5.iloc[0][id_col])
            row_vals = {col: float(mapped_df.iloc[top_idx][col]) for col in NO_TIME_FEATURES}
            _apply_preset(row_vals)
            _reset_what_if_deltas()
            st.session_state.pop("last_single_result", None)
            st.success(f"Loaded {id_col}={top_idx} into Single Check. Switch to the Single Check tab and click Screen Transaction.")

    f1, f2 = st.columns([2.0, 1.0])
    with f1:
        filter_mode = st.radio("Filter queue", ["All", "Flagged Only", "Clear Only"], horizontal=True)
    with f2:
        sort_mode = st.selectbox("Sort by", ["Highest Risk", "Lowest Risk", "Highest Amount"])

    display_df = combined[combined["flagged"]] if filter_mode == "Flagged Only" else (combined[~combined["flagged"]] if filter_mode == "Clear Only" else combined)
    if sort_mode == "Highest Risk":
        display_df = display_df.sort_values("fraud_probability", ascending=False)
    elif sort_mode == "Lowest Risk":
        display_df = display_df.sort_values("fraud_probability", ascending=True)
    elif sort_mode == "Highest Amount" and "Amount" in display_df.columns:
        display_df = display_df.sort_values("Amount", ascending=False)

    if len(display_df) > MAX_PREVIEW_ROWS:
        st.caption(f"Showing first {MAX_PREVIEW_ROWS:,} of {len(display_df):,} rows — download CSV for full results.")

    st.dataframe(
        display_df.head(MAX_PREVIEW_ROWS),
        width="stretch",
        hide_index=True,
        column_config={
            "fraud_probability": st.column_config.ProgressColumn("Probability", min_value=0.0, max_value=1.0, format="%.4f"),
            "risk_score": st.column_config.NumberColumn("Risk Score", format="%.2f"),
        },
    )


def render_diagnostics_tab(bundle: dict[str, Any], qa: dict[str, Any]) -> None:
    """Display Model Card, Base vs Ensemble chart, global SHAP, calibration, and QA grid."""
    st.markdown("#### Model Card")
    mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
    mc1.metric("Architecture", "Stack (LR)")
    mc2.metric("Base Learners", "RF · XGB · SVM")
    mc3.metric("Meta-Learner", "LogReg")
    mc4.metric("Calibration", "Platt Sigmoid")
    mc5.metric("Features", f"{len(bundle.get('feature_columns', NO_TIME_FEATURES))}")
    mc6.metric("Split", "70 / 15 / 15")

    left, right = st.columns([1.15, 0.85])
    with left:
        try:
            if TEST_METRICS_PATH.exists():
                m_df = load_csv_cached(str(TEST_METRICS_PATH))
                b_df = m_df[m_df["operating_point"] == "max_f1"].copy()
                if not b_df.empty:
                    fig_cmp = go.Figure()
                    for metric_col, label, color in [
                        ("pr_auc", "PR-AUC", "#1D4ED8"),
                        ("roc_auc", "ROC-AUC", "#059669"),
                        ("f1", "F1 Score", "#92400E"),
                    ]:
                        fig_cmp.add_trace(go.Bar(name=label, x=b_df["model"], y=b_df[metric_col], marker_color=color))
                    fig_cmp.update_layout(
                        template="plotly_white",
                        title="Base Learners vs. Stacking Ensemble (Sealed Test, max_f1)",
                        barmode="group",
                        height=340,
                        margin=dict(l=20, r=20, t=44, b=40),
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#FFFFFF",
                        font=dict(color="#0F172A"),
                        yaxis=dict(range=[0, 1.05], gridcolor="#E2E8F0"),
                    )
                    st.plotly_chart(fig_cmp, width="stretch")
        except Exception as exc:
            st.error(f"Could not load model comparison chart: {exc}")

        try:
            if not SHAP_IMPORTANCE_PATH.exists():
                raise FileNotFoundError(f"Missing importance table: {SHAP_IMPORTANCE_PATH}")
            imp_df = load_csv_cached(str(SHAP_IMPORTANCE_PATH)).head(15).sort_values("mean_abs_shap", ascending=True)
            fig = go.Figure(go.Bar(x=imp_df["mean_abs_shap"], y=imp_df["feature"], orientation="h", marker_color="#1D4ED8", text=[f"{v:.3f}" for v in imp_df["mean_abs_shap"]], textposition="outside"))
            fig.update_layout(
                template="plotly_white", title="Global Mean |SHAP| Feature Importance (Top 15)",
                xaxis_title="Mean |SHAP value| (XGBoost base learner)", height=360,
                margin=dict(l=15, r=45, t=44, b=36), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                font=dict(color="#0F172A"), xaxis=dict(gridcolor="#E2E8F0"),
            )
            st.plotly_chart(fig, width="stretch")
        except (FileNotFoundError, KeyError, ValueError, OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            st.error(f"Could not load SHAP importance: {exc}")

    with right:
        st.markdown(
            '<div class="card">'
            '<div style="font-size:0.95rem; font-weight:600; color:#0F172A; margin-bottom:0.45rem;">Top 5 Risk Drivers & Model Scope</div>'
            '<p style="font-size:0.84rem; color:#475569; margin:0 0 0.5rem 0;">Top global contributors by mean |SHAP|: <strong>V4, V14, V12, V10, V8</strong>.</p>'
            '<p style="font-size:0.82rem; color:#64748B; margin:0 0 0.45rem 0;">Columns <code>V1</code>–<code>V28</code> are anonymized PCA components produced for confidentiality. No domain or business meanings are assigned.</p>'
            '<p style="font-size:0.82rem; color:#64748B; margin:0;"><strong>Limitations:</strong> Offline benchmark dataset (MLG-ULB 2013). Human-in-the-loop analyst triage only.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        if CALIBRATION_FIG_PATH.exists():
            st.markdown('<div class="card" style="padding:0.65rem;">', unsafe_allow_html=True)
            st.image(str(CALIBRATION_FIG_PATH), caption="Reliability Diagrams (Uncalibrated vs Platt vs Isotonic)", width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("#### System QA & Verification Matrix")
    summary = qa.get("summary", {})
    perf = qa.get("performance", {})
    bundle_mb = BUNDLE_PATH.stat().st_size / (1024 * 1024) if BUNDLE_PATH.exists() else 0.0

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Checks Passed", f"{summary.get('passed', 0)} / {summary.get('total', 0)}")
    t2.metric("Single-Row Latency", f"{perf.get('single_row_ms', 'n/a')} ms")
    t3.metric("Batch Throughput", f"{perf.get('throughput_rows_per_sec', 'n/a')} /s")
    t4.metric("Bundle Size", f"{bundle_mb:.2f} MB")

    qa_filter = st.radio("Filter QA checks", ["All", "Passed", "Failed"], horizontal=True)
    tests = qa.get("tests", [])
    if qa_filter == "Passed":
        tests = [t for t in tests if t.get("status") == "PASS"]
    elif qa_filter == "Failed":
        tests = [t for t in tests if t.get("status") == "FAIL"]

    if tests:
        c_left, c_right = st.columns(2)
        for idx, t in enumerate(tests):
            col = c_left if idx % 2 == 0 else c_right
            status = t.get("status", "UNKNOWN")
            chip_cls = "chip-pass" if status == "PASS" else "chip-fail"
            col.markdown(
                f'<div class="qa-card">'
                f'<div><div style="font-family:var(--font-mono); font-size:0.78rem; font-weight:600; color:#0F172A;">{html.escape(str(t.get("name", "")))}</div>'
                f'<div style="font-size:0.76rem; color:#64748B; margin-top:0.15rem;">{html.escape(str(t.get("actual", "")))}</div></div>'
                f'<span class="meta-chip {chip_cls}">{html.escape(str(status))}</span></div>',
                unsafe_allow_html=True,
            )


def main() -> None:
    """Run the enterprise CRIS fraud screening workbench."""
    st.set_page_config(page_title="CRIS Fraud Screening Workbench", layout="wide")
    st.markdown(DESIGN_CSS, unsafe_allow_html=True)

    bundle = load_bundle()
    try:
        qa = load_json_cached(str(QA_REPORT_PATH)) if QA_REPORT_PATH.exists() else {"verdict": "UNKNOWN", "summary": {}, "performance": {}, "tests": []}
    except (OSError, ValueError) as exc:
        st.warning(f"Could not parse QA report: {exc}")
        qa = {"verdict": "UNKNOWN", "summary": {}, "performance": {}, "tests": []}
    threshold, op_key, preset_thr, short_preset = render_sidebar(bundle)

    is_override = abs(threshold - preset_thr) > 1e-6
    override_chip = f'<span class="meta-chip chip-warn">live cutoff · {threshold:.2f}</span>' if is_override else ""

    st.markdown(
        f'<div class="utility-bar">'
        f'<div class="brand-cluster">'
        f'<svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="28" height="28" rx="7" fill="#1D4ED8"/>'
        f'<path d="M6 15H10L12.5 9.5L15.5 18.5L18 13H22" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        f'</svg>'
        f'<span class="brand-name">CRIS</span>'
        f'<span class="brand-sub">Fraud Screening Workbench</span>'
        f'</div>'
        f'<div class="chip-group">'
        f'<span class="meta-chip chip-accent">{short_preset}</span>'
        f'{override_chip}'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    tab_overview, tab_policy, tab_single, tab_batch, tab_diag = st.tabs([
        "Overview",
        "Policy Lab",
        "Single Check",
        "Batch CSV",
        "Diagnostics",
    ])
    with tab_overview:
        render_overview_tab(bundle["model_name"], bundle["version"], op_key, short_preset, threshold)
    with tab_policy:
        render_policy_lab_tab(bundle["model_name"], threshold)
    with tab_single:
        render_single_check_tab(bundle, threshold, preset_thr)
    with tab_batch:
        render_batch_tab(bundle, threshold, preset_thr)
    with tab_diag:
        render_diagnostics_tab(bundle, qa)


if __name__ == "__main__":
    main()
