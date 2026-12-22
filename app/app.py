"""Credit card fraud screening app using the frozen CRIS model bundle."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cris.explain import explain_single_transaction  # noqa: E402
from cris.features import NO_TIME_FEATURES, PCA_FEATURES  # noqa: E402
from cris.predict import load_bundle as _load_bundle_from_disk  # noqa: E402
from cris.predict import predict_transactions  # noqa: E402

BUNDLE_PATH = ROOT / "models/final/cris_bundle.joblib"
LOGO_PATH = ROOT / "logo.png"
TEST_METRICS_PATH = ROOT / "results/tables/phase6_final_test.csv"
CONFUSION_MATRIX_PATH = ROOT / "results/figures/phase6_confusion_matrices.png"
SHAP_SUMMARY_PATH = ROOT / "results/figures/shap_global_summary.png"

PREDICTION_COLUMNS = [
    "risk_score",
    "fraud_probability",
    "risk_tier",
    "flagged",
    "recommendation",
]

TIER_COLORS = {
    "Low": "#22C55E",
    "Medium": "#F59E0B",
    "High": "#EF4444",
}

MINIMAL_CSS = """
<style>
  .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
  }
  footer { visibility: hidden; }
  #MainMenu { visibility: hidden; }
</style>
"""


@st.cache_resource
def load_bundle() -> dict[str, Any]:
    """Load and cache the frozen model bundle."""
    return _load_bundle_from_disk(BUNDLE_PATH)


def render_sidebar(bundle: dict[str, Any]) -> tuple[float, str]:
    """Render sidebar logo, operating point selector, and model version."""
    thr_high = float(bundle["threshold_max_f1"])
    thr_low = float(bundle["threshold_low_burden"])

    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=140)
        st.subheader("Settings")
        options = {
            f"High Precision ({thr_high:.2f})": (thr_high, "max_f1"),
            f"Low Burden ({thr_low:.2f})": (thr_low, "low_burden_fp_le_10"),
        }
        choice = st.radio("Operating point", list(options.keys()), index=0)
        st.caption(f"{bundle['model_name']}, Platt calibrated")

    return options[choice]


def render_overview_tab(model_name: str, op_key: str) -> None:
    """Display sealed test metrics and confusion matrix."""
    if not TEST_METRICS_PATH.exists():
        st.error(f"Missing metrics file: {TEST_METRICS_PATH}")
        return

    df_metrics = pd.read_csv(TEST_METRICS_PATH)
    row = df_metrics[
        (df_metrics["model"] == model_name) & (df_metrics["operating_point"] == op_key)
    ]
    if row.empty:
        st.error("Matching operating point not found in test metrics.")
        return

    r = row.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PR-AUC", f"{r['pr_auc']:.4f}")
    c2.metric("Precision", f"{100.0 * r['precision']:.1f}%")
    c3.metric("Recall", f"{100.0 * r['recall']:.1f}%")
    c4.metric("False Alarms", f"{int(r['fp'])} / {int(r['tn'] + r['fp'] + r['tp'] + r['fn']):,}")

    if CONFUSION_MATRIX_PATH.exists():
        st.image(str(CONFUSION_MATRIX_PATH), use_container_width=True)
    else:
        st.error(f"Missing figure: {CONFUSION_MATRIX_PATH}")


def render_single_check_tab(bundle: dict[str, Any], threshold: float) -> None:
    """Render single transaction input form, score, and local SHAP chart."""
    b1, b2, b3 = st.columns(3)
    if b1.button("Load Sample Fraud", use_container_width=True):
        st.session_state["tx_values"] = dict(bundle["sample_fraud"])
    if b2.button("Load Sample Legit", use_container_width=True):
        st.session_state["tx_values"] = dict(bundle["sample_legit"])

    defaults = st.session_state.get("tx_values", {col: 0.0 for col in NO_TIME_FEATURES})
    values: dict[str, float] = {}

    values["Amount"] = st.number_input(
        "Amount",
        value=float(defaults.get("Amount", 0.0)),
        format="%.2f",
    )
    with st.expander("Input features (V1 to V28)", expanded=False):
        cols = st.columns(4)
        for idx, feat in enumerate(PCA_FEATURES):
            values[feat] = cols[idx % 4].number_input(
                feat,
                value=float(defaults.get(feat, 0.0)),
                format="%.4f",
            )

    if b3.button("Check Transaction", type="primary", use_container_width=True):
        row_df = pd.DataFrame([values])[NO_TIME_FEATURES]
        res = predict_transactions(row_df, bundle=bundle, threshold=threshold).iloc[0]

        tier = str(res["risk_tier"])
        color = TIER_COLORS.get(tier, "#6B7280")
        m1, m2, m3 = st.columns(3)
        m1.metric("Risk Score", f"{res['risk_score']:.2f} / 100")
        m2.markdown(
            f"**Risk Tier**  \n"
            f"<span style='color:{color}; font-size:1.5rem; font-weight:600;'>{tier}</span>",
            unsafe_allow_html=True,
        )
        m3.metric("Flagged", "Yes" if bool(res["flagged"]) else "No")

        st.write(str(res["recommendation"]))

        contrib = explain_single_transaction(row_df, bundle=bundle, top_k=10)
        st.bar_chart(contrib.set_index("feature")["shap_value"])


def render_batch_tab(bundle: dict[str, Any], threshold: float) -> None:
    """Render batch CSV upload, screening summary, table, and download."""
    uploaded = st.file_uploader("Upload CSV (V1 to V28 and Amount)", type=["csv"])
    if uploaded is None:
        return

    try:
        raw_df = pd.read_csv(uploaded)
        scored = predict_transactions(raw_df, bundle=bundle, threshold=threshold)
    except Exception as exc:
        st.error(f"Could not score CSV: {exc}")
        return

    other_cols = [c for c in raw_df.columns if c not in PREDICTION_COLUMNS]
    ordered_other = (
        ["Amount"] + [c for c in other_cols if c != "Amount"]
        if "Amount" in other_cols
        else other_cols
    )
    combined = pd.concat(
        [
            scored[PREDICTION_COLUMNS].reset_index(drop=True),
            raw_df[ordered_other].reset_index(drop=True),
        ],
        axis=1,
    )

    flagged_only = st.toggle("Show flagged only", value=False)
    total = len(combined)
    flagged_count = int(combined["flagged"].sum())

    m1, m2, m3 = st.columns(3)
    m1.metric("Total", f"{total:,}")
    m2.metric("Flagged", f"{flagged_count:,}")
    m3.metric("Alert Rate", f"{100.0 * flagged_count / total:.3f}%" if total else "0.000%")

    display_df = combined[combined["flagged"]] if flagged_only else combined
    st.dataframe(display_df.head(500), use_container_width=True)

    st.download_button(
        "Download scored CSV",
        data=combined.to_csv(index=False).encode("utf-8"),
        file_name="cris_scored_transactions.csv",
        mime="text/csv",
    )


def render_explainability_tab() -> None:
    """Render global SHAP summary plot."""
    if SHAP_SUMMARY_PATH.exists():
        st.image(str(SHAP_SUMMARY_PATH), use_container_width=True)
    else:
        st.error(f"Missing figure: {SHAP_SUMMARY_PATH}")
    st.caption("V1 to V28 are anonymized PCA components with no assigned business meanings.")


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(page_title="Credit Card Fraud Screening", layout="wide")
    st.markdown(MINIMAL_CSS, unsafe_allow_html=True)
    st.title("Credit Card Fraud Screening")

    bundle = load_bundle()
    threshold, op_key = render_sidebar(bundle)

    tab_overview, tab_single, tab_batch, tab_explain = st.tabs([
        "Overview",
        "Single Check",
        "Batch CSV",
        "Explainability",
    ])
    with tab_overview:
        render_overview_tab(bundle["model_name"], op_key)
    with tab_single:
        render_single_check_tab(bundle, threshold)
    with tab_batch:
        render_batch_tab(bundle, threshold)
    with tab_explain:
        render_explainability_tab()


if __name__ == "__main__":
    main()
