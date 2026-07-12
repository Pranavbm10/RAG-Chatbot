"""
ingestion_test_app.py
─────────────────────
Streamlit dashboard for the ingestion / PDF-extraction pipeline test suite.
Renders ingestion_test_results.jsonl + ingestion_test_summary.json produced by
ingestion_test_runner.py.

Mirrors the visual language of eval_app.py: same header block, sidebar,
metric cards, colour palette, and result-row style.

Launch:
    streamlit run ingestion_test_app.py
"""

import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

RESULTS_FILE = "ingestion_test_results.jsonl"
SUMMARY_FILE = "ingestion_test_summary.json"

CATEGORY_MAP = {
    1:  "File Validation",
    2:  "Performance",
    3:  "Content Extraction",
    4:  "Structural Extraction",
    5:  "Reading Order",
    6:  "Table Extraction",
    7:  "Formula Extraction",
    8:  "Chunking Validation",
    9:  "Metadata Validation",
    10: "Embedding Validation",
    11: "Retrieval Validation",
    12: "End-to-End RAG",
    14: "Logging Validation",
    15: "DOCX Extraction",
    16: "System & Edge Cases",
}

STATUS_COLOR = {
    "pass":  ("#D4EFDD", "#1A5C1A"),
    "fail":  ("#FADBD8", "#922B21"),
    "skip":  ("#EBEBEB", "#666666"),
    "error": ("#FDEBD0", "#7D3C0E"),
}

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Ingestion Test Dashboard — Brillio",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS (matches eval_app.py exactly) ────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
#MainMenu, footer { visibility: hidden; }
.stApp { background: #EBF0F6; }
.block-container { padding-top: 1.6rem !important; max-width: 1200px !important; margin: 0 auto; }

.metric-card {
    background: #FFFFFF;
    border: 1px solid #D8E4EF;
    border-radius: 14px;
    padding: 18px 22px;
    text-align: center;
    box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    height: 140px;
    display: flex; flex-direction: column;
    justify-content: center; align-items: center;
}
.metric-label {
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.1em; color: #6B8FA8; margin-bottom: 6px;
}
.metric-value { font-size: 2.2rem; font-weight: 700; color: #0F2540; line-height: 1; }
.metric-sub { font-size: 0.75rem; color: #8BACC0; margin-top: 4px; }

.section-header {
    font-size: 0.85rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.1em; color: #3A6B8A;
    padding: 12px 0 6px; border-bottom: 1px solid #D8E4EF; margin-bottom: 14px;
}

.eval-title {
    background: linear-gradient(135deg, #0B1929 0%, #163C60 60%, #1B4F7A 100%);
    border-radius: 14px; padding: 20px 28px; margin-bottom: 20px;
    display: flex; align-items: center; gap: 16px; border: 1px solid #1E5A8A;
}
.eval-title-icon { font-size: 1.8rem; }
.eval-title-text { color: #FFFFFF; font-size: 1.3rem; font-weight: 700; margin: 0; }
.eval-title-sub  { color: #6EA8CC; font-size: 0.8rem; margin: 2px 0 0; }

.stButton > button {
    background: linear-gradient(135deg, #1A5276, #1F6FA3) !important;
    color: #FFFFFF !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    padding: 0.55rem 1.4rem !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #2471A3, #2E93D4) !important;
}

.result-row {
    background: #FFFFFF; border: 1px solid #D8E4EF;
    border-radius: 10px; padding: 14px 18px; margin-bottom: 10px;
}
.test-id { font-family: monospace; color: #3A6B8A; font-weight: 700; font-size: 0.78rem; }
.test-obj { color: #0F2540; font-weight: 600; font-size: 0.92rem; margin: 4px 0 6px; }
.test-meta { color: #6B8FA8; font-size: 0.75rem; }
.status-badge {
    display: inline-block; padding: 3px 12px; border-radius: 12px;
    font-size: 0.7rem; font-weight: 800; text-transform: uppercase;
    letter-spacing: 0.08em;
}
.priority-badge {
    display: inline-block; padding: 2px 8px; border-radius: 4px;
    font-size: 0.68rem; font-weight: 700; letter-spacing: 0.05em;
    margin-left: 6px;
}
.pri-Critical { background: #922B21; color: #FFFFFF; }
.pri-High     { background: #B9770E; color: #FFFFFF; }
.pri-Medium   { background: #1F6FA3; color: #FFFFFF; }
.pri-Low      { background: #566573; color: #FFFFFF; }

.gate-BLOCK  { color: #922B21; }
.gate-REVIEW { color: #B9770E; }
.gate-PASS   { color: #1A5C1A; }

[data-testid="stSidebar"] {
    background: linear-gradient(175deg, #0B1929 0%, #0F2540 60%, #0D1F38 100%) !important;
    border-right: 1px solid #1C3A55 !important;
}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
[data-testid="stSidebar"] label { color: #A8BDD0 !important; }
</style>
""", unsafe_allow_html=True)


# ── Data loaders ─────────────────────────────────────────────────────────────

@st.cache_data
def load_results() -> tuple:
    if not os.path.exists(RESULTS_FILE) or not os.path.exists(SUMMARY_FILE):
        return None, None
    rows = []
    with open(RESULTS_FILE, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    with open(SUMMARY_FILE, encoding="utf-8") as fh:
        summary = json.load(fh)
    df = pd.DataFrame(rows)
    return df, summary


def _gauge(value: float, title: str, max_val: float = 1.0,
           good: float = 0.9, warn: float = 0.7) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"font": {"size": 28, "color": "#0F2540"},
                "valueformat": ".2%" if max_val == 1.0 else ".2f"},
        title={"text": title, "font": {"size": 13, "color": "#6B8FA8"}},
        gauge={
            "axis": {"range": [0, max_val], "tickcolor": "#C8D8E8"},
            "bar": {"color": "#1F6FA3", "thickness": 0.25},
            "bgcolor": "#EBF0F6", "borderwidth": 0,
            "steps": [
                {"range": [0, max_val * warn],  "color": "#FADBD8"},
                {"range": [max_val * warn, max_val * good], "color": "#FEF9E7"},
                {"range": [max_val * good, max_val], "color": "#D4EFDD"},
            ],
        },
    ))
    fig.update_layout(
        height=200, margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;padding-bottom:16px;">
        <div style="width:36px;height:36px;background:linear-gradient(135deg,#1A6FAA,#2E93D4);
                    border-radius:9px;display:flex;align-items:center;justify-content:center;
                    font-size:1.1rem;">🧪</div>
        <div>
            <div style="color:#FFFFFF;font-weight:800;font-size:1rem;">INGEST TESTS</div>
            <div style="color:#4A7EA0;font-size:0.65rem;text-transform:uppercase;
                        letter-spacing:0.1em;">Pipeline QA & Gate</div>
        </div>
    </div>
    <hr style="border:none;border-top:1px solid rgba(255,255,255,0.07);margin:0 0 16px;">
    """, unsafe_allow_html=True)

    st.markdown('<div style="color:#3E6E8A;font-size:0.67rem;font-weight:700;'
                'text-transform:uppercase;letter-spacing:0.12em;'
                'margin-bottom:10px;">Test Categories</div>', unsafe_allow_html=True)

    selected_cats = st.multiselect(
        "Run categories",
        options=list(CATEGORY_MAP.keys()),
        default=list(CATEGORY_MAP.keys()),
        format_func=lambda i: f"{i:02d} — {CATEGORY_MAP[i]}",
        key="cats_select",
    )

    pdf_dir = st.text_input("PDF directory", value="./dummy_data/PDFs")
    docx_dir = st.text_input("DOCX directory", value="./dummy_data/DOCX")

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("▶  Run Ingestion Tests", use_container_width=True)

    st.markdown("""
    <hr style="border:none;border-top:1px solid rgba(255,255,255,0.07);margin:12px 0;">
    <div style="font-size:0.72rem;color:#3E6E8A;line-height:1.6;padding:8px;">
        <strong style="color:#5BAADC;">What this suite verifies</strong><br>
        15 categories × ~45 parameterised tests covering the full ingestion
        pipeline: file safety, latency budgets, text-recovery ratio, chunk-size
        distribution, metadata completeness, embedding shape, retrieval
        round-trips, and dedicated DOCX loader parity.<br><br>
        <strong style="color:#5BAADC;">Release gates</strong><br>
        <span style="color:#27AE60;">PASS</span>&nbsp;— no Critical/High failures<br>
        <span style="color:#E67E22;">REVIEW</span>&nbsp;— High failures present<br>
        <span style="color:#E74C3C;">BLOCK</span>&nbsp;— any Critical failure
    </div>
    """, unsafe_allow_html=True)


# ── Run trigger ──────────────────────────────────────────────────────────────

if run_btn:
    if not selected_cats:
        st.error("Select at least one category.")
        st.stop()
    cats_arg = ",".join(str(c) for c in selected_cats)
    cmd = [sys.executable, "ingestion_test_runner.py",
           "--categories", cats_arg,
           "--pdf-dir", pdf_dir,
           "--docx-dir", docx_dir]
    prog = st.empty()
    prog.info(f"⏳ Running {len(selected_cats)} categor{'y' if len(selected_cats)==1 else 'ies'}. "
              "This can take several minutes on first run "
              "(BGE model + ProcessPool warmup).")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")
    prog.empty()
    if result.returncode == 0:
        st.success("✅ Tests complete.")
    elif result.returncode == 2:
        st.error("🚫 Release gate: BLOCK (Critical failures). Details below.")
    else:
        st.error("Test runner errored.")
    with st.expander("Runner output"):
        st.code((result.stdout or "") + "\n" + (result.stderr or ""))
    load_results.clear()


# ── Load results ─────────────────────────────────────────────────────────────

df, summary = load_results()

# ── Header ───────────────────────────────────────────────────────────────────

run_ts = ""
if summary:
    try:
        run_ts = datetime.fromisoformat(summary["run_at"]).strftime("%b %d, %Y  %H:%M")
    except Exception:
        run_ts = summary.get("run_at", "")

st.markdown(f"""
<div class="eval-title">
    <div class="eval-title-icon">🧪</div>
    <div>
        <div class="eval-title-text">Ingestion Pipeline Test Dashboard</div>
        <div class="eval-title-sub">
            {"Last run: " + run_ts if run_ts else "No test results found — run tests from the sidebar."}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── No-data state ────────────────────────────────────────────────────────────

if df is None or summary is None:
    st.markdown("""
    <div style="text-align:center;padding:60px 24px;color:#8BACC0;">
        <div style="font-size:3rem;margin-bottom:14px;">🧪</div>
        <div style="font-size:1.1rem;font-weight:600;color:#2C4A62;margin-bottom:8px;">
            No test results yet
        </div>
        <div style="font-size:0.875rem;max-width:520px;margin:0 auto;line-height:1.7;">
            Click <strong>▶ Run Ingestion Tests</strong> in the sidebar to validate
            the pipeline against production-readiness criteria.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ── Release gate banner ──────────────────────────────────────────────────────

gate = summary.get("release_gate", "PASS")
gate_style = {
    "PASS":   ("#D4EFDD", "#1A5C1A", "✅  RELEASE GATE — PASS"),
    "REVIEW": ("#FEF9E7", "#7D6608", "⚠️  RELEASE GATE — REVIEW"),
    "BLOCK":  ("#FADBD8", "#922B21", "🚫  RELEASE GATE — BLOCK"),
}[gate]
st.markdown(f"""
<div style="background:{gate_style[0]};border:1px solid {gate_style[1]}22;
            border-radius:12px;padding:14px 20px;margin-bottom:16px;
            display:flex;justify-content:space-between;align-items:center;">
    <div style="color:{gate_style[1]};font-weight:800;letter-spacing:0.08em;">
        {gate_style[2]}
    </div>
    <div style="color:{gate_style[1]};font-size:0.85rem;">
        Critical failures: <strong>{summary['critical_failures']}</strong> &nbsp;•&nbsp;
        High failures: <strong>{summary['high_failures']}</strong> &nbsp;•&nbsp;
        Total: <strong>{summary['total_tests']}</strong>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Metric cards ─────────────────────────────────────────────────────────────

st.markdown('<div class="section-header">Suite Summary</div>', unsafe_allow_html=True)
c1, c2, c3, c4, c5 = st.columns(5)

def _metric(col, label: str, value: str, sub: str):
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)

_metric(c1, "Pass Rate", f"{summary['pass_rate']*100:.1f}%",
        f"{summary['pass']} / {summary['total_tests']} passed")
_metric(c2, "Failures",  str(summary["fail"]),  "assertion failed")
_metric(c3, "Errors",    str(summary["error"]), "runtime exception")
_metric(c4, "Skipped",   str(summary["skip"]),  "missing fixture / index")
_metric(c5, "Avg Duration", f"{summary['avg_duration_s']:.2f}s",
        f"total {summary['total_duration_s']:.1f}s")

st.markdown("<br>", unsafe_allow_html=True)


# ── Gauge row ────────────────────────────────────────────────────────────────

st.markdown('<div class="section-header">Quality Gauges</div>', unsafe_allow_html=True)
g1, g2, g3 = st.columns(3)
g1.plotly_chart(_gauge(summary["pass_rate"], "Overall Pass Rate"),
                use_container_width=True)

# Critical pass rate
crit_total = sum(1 for _, r in df.iterrows() if r["priority"] == "Critical")
crit_pass = sum(1 for _, r in df.iterrows()
                 if r["priority"] == "Critical" and r["status"] == "pass")
crit_rate = crit_pass / crit_total if crit_total else 1.0
g2.plotly_chart(_gauge(crit_rate, "Critical Pass Rate"),
                use_container_width=True)

# Category coverage
covered = df["category"].nunique()
g3.plotly_chart(_gauge(covered / len(CATEGORY_MAP), "Category Coverage"),
                use_container_width=True)


# ── Category breakdown ───────────────────────────────────────────────────────

st.markdown('<div class="section-header">Per-Category Breakdown</div>', unsafe_allow_html=True)

by_cat = summary.get("by_category", {})
cat_rows = []
for cat, counts in by_cat.items():
    cat_rows.extend([
        {"category": cat, "status": "pass",  "count": counts.get("pass", 0)},
        {"category": cat, "status": "fail",  "count": counts.get("fail", 0)},
        {"category": cat, "status": "error", "count": counts.get("error", 0)},
        {"category": cat, "status": "skip",  "count": counts.get("skip", 0)},
    ])
cat_df = pd.DataFrame(cat_rows)
cat_df = cat_df[cat_df["count"] > 0]

fig_cat = px.bar(
    cat_df, x="category", y="count", color="status",
    color_discrete_map={"pass": "#27AE60", "fail": "#E74C3C",
                         "error": "#E67E22", "skip": "#95A5A6"},
    labels={"category": "", "count": "Tests"},
    title="Test outcomes by category",
)
fig_cat.update_layout(
    barmode="stack", height=340,
    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    font_family="Inter",
    margin=dict(l=10, r=10, t=40, b=80),
    title_font_size=13, title_font_color="#6B8FA8",
    xaxis_tickangle=-25,
)
st.plotly_chart(fig_cat, use_container_width=True)


# ── Category / priority filters ──────────────────────────────────────────────

st.markdown('<div class="section-header">Test Results</div>', unsafe_allow_html=True)

f1, f2, f3 = st.columns([2, 2, 2])
cat_filter = f1.multiselect("Category", options=sorted(df["category"].unique()),
                             default=sorted(df["category"].unique()))
status_filter = f2.multiselect("Status", options=["pass", "fail", "error", "skip"],
                                default=["fail", "error", "skip", "pass"])
priority_filter = f3.multiselect("Priority",
                                  options=["Critical", "High", "Medium", "Low"],
                                  default=["Critical", "High", "Medium", "Low"])

view = df[
    df["category"].isin(cat_filter)
    & df["status"].isin(status_filter)
    & df["priority"].isin(priority_filter)
].copy()

# Failures first, then by category
status_order = {"error": 0, "fail": 1, "skip": 2, "pass": 3}
view["_rank"] = view["status"].map(status_order)
view = view.sort_values(["_rank", "category", "test_id"])

st.caption(f"Showing {len(view)} of {len(df)} tests")


# ── Test-row rendering ───────────────────────────────────────────────────────

for _, r in view.iterrows():
    bg, fg = STATUS_COLOR.get(r["status"], ("#EBEBEB", "#333"))
    st.markdown(f"""
    <div class="result-row">
        <div style="display:flex;justify-content:space-between;align-items:center;">
            <div>
                <span class="test-id">{r['test_id']}</span>
                <span class="priority-badge pri-{r['priority']}">{r['priority']}</span>
                <span class="test-meta">&nbsp;· {r['category']}</span>
            </div>
            <div>
                <span class="status-badge"
                      style="background:{bg};color:{fg};">{r['status']}</span>
                <span style="color:#6B8FA8;font-size:0.75rem;margin-left:10px;">
                    {r['duration_s']:.2f}s</span>
            </div>
        </div>
        <div class="test-obj">{r['objective']}</div>
        {f'<div style="color:#922B21;font-size:0.78rem;margin-bottom:6px;">'
         f'⚠ {r["message"]}</div>' if r["status"] in ("fail","error") and r["message"] else ""}
        {f'<div style="color:#7D6608;font-size:0.78rem;margin-bottom:6px;">'
         f'⏭ {r["message"]}</div>' if r["status"] == "skip" and r["message"] else ""}
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Metrics & input"):
        c_l, c_r = st.columns(2)
        c_l.markdown("**Metrics**")
        c_l.json(r["metrics"])
        c_r.markdown("**Inputs**")
        c_r.json(r["input_meta"])


# ── Thresholds footer ────────────────────────────────────────────────────────

with st.expander("Production Acceptance Thresholds (contract)"):
    st.json(summary.get("thresholds", {}))
