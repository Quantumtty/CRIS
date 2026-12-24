"""Self-contained HTML executive summary report builders for CRIS.

Uses inline institutional CSS with zero external CDNs, fonts, or scripts.
All string inputs are escaped with html.escape to prevent XSS.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
from typing import Any

import pandas as pd


_REPORT_CSS = """
  body {
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: #F6F8FB;
    color: #0F172A;
    margin: 0;
    padding: 32px;
  }
  .sheet {
    max-width: 960px;
    margin: 0 auto;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 28px 32px;
  }
  .hdr {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 2px solid #1D4ED8;
    padding-bottom: 12px;
    margin-bottom: 20px;
  }
  h1 { font-size: 20px; margin: 0; color: #0F172A; }
  h2 { font-size: 14px; margin: 22px 0 10px 0; color: #0F172A; text-transform: uppercase; letter-spacing: 0.04em; }
  .meta { font-size: 12px; color: #64748B; font-family: ui-monospace, Consolas, monospace; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px; }
  .kpi { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px 14px; }
  .kpi-lbl { font-size: 11px; text-transform: uppercase; color: #64748B; font-weight: 600; }
  .kpi-val { font-size: 18px; font-weight: 700; color: #0F172A; font-family: ui-monospace, Consolas, monospace; margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #E2E8F0; }
  th { background: #F1F5F9; color: #334155; font-weight: 600; }
  .disclaimer {
    margin-top: 22px;
    padding: 10px 14px;
    background: #F1F5F9;
    border-left: 3px solid #1D4ED8;
    border-radius: 4px;
    font-size: 11.5px;
    color: #475569;
  }
"""


def _now_utc_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def build_overview_report_html(
    model_name: str,
    version: str,
    threshold: float,
    primary_row: dict[str, Any],
    comparison_df: pd.DataFrame,
) -> str:
    """Build a self-contained HTML executive summary for sealed test evaluation."""
    total_tx = int(primary_row["tn"] + primary_row["fp"] + primary_row["fn"] + primary_row["tp"])
    rows_html = []
    for _, r in comparison_df.iterrows():
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(str(r['model']))}</td>"
            f"<td>{html.escape(str(r['operating_point']))}</td>"
            f"<td>{float(r['threshold']):.2f}</td>"
            f"<td>{float(r['pr_auc']):.4f}</td>"
            f"<td>{float(r['roc_auc']):.4f}</td>"
            f"<td>{100.0 * float(r['precision']):.1f}%</td>"
            f"<td>{100.0 * float(r['recall']):.1f}%</td>"
            f"<td>{float(r['f1']):.4f}</td>"
            f"<td>{int(r['fp'])}</td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CRIS Executive Summary Report</title>
<style>{_REPORT_CSS}</style>
</head>
<body>
  <div class="sheet">
    <div class="hdr">
      <div>
        <h1>CRIS Fraud Screening — Executive Summary</h1>
        <div class="meta">Model: {html.escape(str(model_name))} (v{html.escape(str(version))}) · Calibration: Platt Sigmoid · Preset Cutoff: {float(threshold):.2f}</div>
      </div>
      <div class="meta">{_now_utc_str()}</div>
    </div>

    <h2>Sealed Chronological Test Metrics ({total_tx:,} transactions)</h2>
    <div class="kpis">
      <div class="kpi"><div class="kpi-lbl">PR-AUC</div><div class="kpi-val">{float(primary_row['pr_auc']):.4f}</div></div>
      <div class="kpi"><div class="kpi-lbl">Precision</div><div class="kpi-val">{100.0 * float(primary_row['precision']):.1f}%</div></div>
      <div class="kpi"><div class="kpi-lbl">Recall</div><div class="kpi-val">{100.0 * float(primary_row['recall']):.1f}%</div></div>
      <div class="kpi"><div class="kpi-lbl">False Alarms</div><div class="kpi-val">{int(primary_row['fp'])} / {total_tx:,}</div></div>
    </div>

    <h2>Model Benchmark Comparison</h2>
    <table>
      <thead>
        <tr>
          <th>Model</th><th>Operating Point</th><th>Thr</th><th>PR-AUC</th>
          <th>ROC-AUC</th><th>Precision</th><th>Recall</th><th>F1</th><th>FP</th>
        </tr>
      </thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>

    <div class="disclaimer">
      <strong>Governance Disclaimer:</strong> Human-in-the-loop analyst triage only; offline benchmark dataset
      (MLG-ULB Credit Card Fraud, deduplicated 283,726 rows, chronological 70/15/15 split).
      Columns V1–V28 are anonymized PCA components with no assigned business meanings.
    </div>
  </div>
</body>
</html>"""


def build_batch_report_html(
    model_name: str,
    version: str,
    threshold: float,
    total: int,
    flagged: int,
    high_risk: int,
    elapsed_ms: float,
    top_flagged_df: pd.DataFrame,
    source_name: str = "",
) -> str:
    """Build a self-contained HTML summary report for a batch CSV screening run."""
    alert_rate = (100.0 * flagged / total) if total > 0 else 0.0
    source_html = (
        f" · Source: {html.escape(str(source_name))}"
        if source_name
        else ""
    )
    rows_html = []
    for _, r in top_flagged_df.head(10).iterrows():
        amt_str = f"${float(r['Amount']):.2f}" if "Amount" in r and pd.notna(r["Amount"]) else "n/a"
        status = "FLAGGED" if bool(r["flagged"]) else "CLEAR"
        row_id_safe = html.escape(str(r["row_id"]))
        rows_html.append(
            "<tr>"
            f"<td>{row_id_safe}</td>"
            f"<td>{html.escape(amt_str)}</td>"
            f"<td>{float(r['fraud_probability']):.4f}</td>"
            f"<td>{float(r['risk_score']):.2f}</td>"
            f"<td>{status}</td>"
            "</tr>"
        )

    body_rows = "".join(rows_html) if rows_html else '<tr><td colspan="5">No flagged transactions in this batch.</td></tr>'
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CRIS Batch Screening Report</title>
<style>{_REPORT_CSS}</style>
</head>
<body>
  <div class="sheet">
    <div class="hdr">
      <div>
        <h1>CRIS Batch Screening Report</h1>
        <div class="meta">Model: {html.escape(str(model_name))} (v{html.escape(str(version))}) · Calibration: Platt Sigmoid · Active Cutoff: {float(threshold):.2f}{source_html}</div>
      </div>
      <div class="meta">{_now_utc_str()}</div>
    </div>

    <h2>Batch Summary</h2>
    <div class="kpis">
      <div class="kpi"><div class="kpi-lbl">Total Screened</div><div class="kpi-val">{int(total):,}</div></div>
      <div class="kpi"><div class="kpi-lbl">Flagged Alerts</div><div class="kpi-val">{int(flagged):,} ({alert_rate:.2f}%)</div></div>
      <div class="kpi"><div class="kpi-lbl">High Prob (&ge;0.80)</div><div class="kpi-val">{int(high_risk):,}</div></div>
      <div class="kpi"><div class="kpi-lbl">Scoring Time</div><div class="kpi-val">{float(elapsed_ms):.1f} ms</div></div>
    </div>

    <h2>Top Flagged Transactions (Up to 10)</h2>
    <table>
      <thead>
        <tr><th>Row ID</th><th>Amount</th><th>Calibrated Prob</th><th>Risk Score</th><th>Verdict</th></tr>
      </thead>
      <tbody>{body_rows}</tbody>
    </table>

    <div class="disclaimer">
      <strong>Governance Disclaimer:</strong> Human-in-the-loop analyst triage only; offline benchmark dataset.
      All flagged transactions should be verified by a qualified risk analyst prior to action.
    </div>
  </div>
</body>
</html>"""
