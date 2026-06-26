"""
eval_app.py
───────────
Streamlit evaluation dashboard for the RAG chatbot.

Shows MRR, NDCG@k, LLM judge scores, and keyword recall stats with
interactive Plotly charts. Can also trigger a new evaluation run.

Launch:
  streamlit run eval_app.py
"""

import os
import sys
import json
import subprocess
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

RESULTS_FILE = "eval_results.jsonl"
SUMMARY_FILE = "eval_summary.json"
TEST_FILE    = "test.jsonl"

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Eval Dashboard — Brillio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
#MainMenu, footer { visibility: hidden; }
.stApp { background: #EBF0F6; }
.block-container { padding-top: 1.6rem !important; max-width: 1200px !important; margin: 0 auto; }

/* ── Metric cards ── */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #D8E4EF;
    border-radius: 14px;
    padding: 18px 22px;
    text-align: center;
    box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    height: 140px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
}
.metric-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #6B8FA8;
    margin-bottom: 6px;
}
.metric-value {
    font-size: 2.2rem;
    font-weight: 700;
    color: #0F2540;
    line-height: 1;
}
.metric-sub {
    font-size: 0.75rem;
    color: #8BACC0;
    margin-top: 4px;
}

/* ── Section headers ── */
.section-header {
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #3A6B8A;
    padding: 12px 0 6px;
    border-bottom: 1px solid #D8E4EF;
    margin-bottom: 14px;
}

/* ── Page title ── */
.eval-title {
    background: linear-gradient(135deg, #0B1929 0%, #163C60 60%, #1B4F7A 100%);
    border-radius: 14px;
    padding: 20px 28px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 16px;
    border: 1px solid #1E5A8A;
}
.eval-title-icon { font-size: 1.8rem; }
.eval-title-text { color: #FFFFFF; font-size: 1.3rem; font-weight: 700; margin: 0; }
.eval-title-sub  { color: #6EA8CC; font-size: 0.8rem; margin: 2px 0 0; }

/* ── Run eval button ── */
.stButton > button {
    background: linear-gradient(135deg, #1A5276, #1F6FA3) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.4rem !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #2471A3, #2E93D4) !important;
}

/* ── Result table ── */
.result-row {
    background: #FFFFFF;
    border: 1px solid #D8E4EF;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 10px;
}
.result-q { font-weight: 600; color: #0F2540; font-size: 0.9rem; margin-bottom: 6px; }
.score-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.72rem;
    font-weight: 700;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(175deg, #0B1929 0%, #0F2540 60%, #0D1F38 100%) !important;
    border-right: 1px solid #1C3A55 !important;
}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
[data-testid="stSidebar"] label { color: #A8BDD0 !important; }
</style>
""", unsafe_allow_html=True)


# ── Data loading (cached) ─────────────────────────────────────────────────────

@st.cache_data
def load_results() -> tuple:
    """Load eval_results.jsonl and eval_summary.json. Returns (df, summary)."""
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


@st.cache_data
def load_test_cases() -> list:
    if not os.path.exists(TEST_FILE):
        return []
    cases = []
    with open(TEST_FILE, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


# ── Helpers ───────────────────────────────────────────────────────────────────

def _score_color(score: int) -> tuple:
    """Return (bg_color, text_color) for a judge score 1-5."""
    return {
        5: ("#D4EFDD", "#1A5C1A"),
        4: ("#D6EAF8", "#1A4A6E"),
        3: ("#FEF9E7", "#7D6608"),
        2: ("#FDEBD0", "#784212"),
        1: ("#FADBD8", "#922B21"),
        0: ("#EBEBEB", "#666666"),
    }.get(score, ("#EBEBEB", "#666666"))


def _gauge(value: float, title: str, max_val: float = 1.0) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"font": {"size": 28, "color": "#0F2540"}, "valueformat": ".3f"},
        title={"text": title, "font": {"size": 13, "color": "#6B8FA8"}},
        gauge={
            "axis": {"range": [0, max_val], "tickwidth": 1, "tickcolor": "#C8D8E8"},
            "bar": {"color": "#1F6FA3", "thickness": 0.25},
            "bgcolor": "#EBF0F6",
            "borderwidth": 0,
            "steps": [
                {"range": [0, max_val * 0.4],  "color": "#FADBD8"},
                {"range": [max_val * 0.4, max_val * 0.7], "color": "#FEF9E7"},
                {"range": [max_val * 0.7, max_val], "color": "#D4EFDD"},
            ],
            "threshold": {
                "line": {"color": "#E74C3C", "width": 2},
                "thickness": 0.75,
                "value": value,
            },
        },
    ))
    fig.update_layout(
        height=200,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ── Sidebar: run configuration ────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;padding-bottom:16px;">
        <div style="width:36px;height:36px;background:linear-gradient(135deg,#1A6FAA,#2E93D4);
                    border-radius:9px;display:flex;align-items:center;justify-content:center;
                    font-size:1.1rem;">📊</div>
        <div>
            <div style="color:#FFFFFF;font-weight:800;font-size:1rem;">EVAL DASHBOARD</div>
            <div style="color:#4A7EA0;font-size:0.65rem;text-transform:uppercase;
                        letter-spacing:0.1em;">RAG Quality Metrics</div>
        </div>
    </div>
    <hr style="border:none;border-top:1px solid rgba(255,255,255,0.07);margin:0 0 16px;">
    """, unsafe_allow_html=True)

    st.markdown('<div style="color:#3E6E8A;font-size:0.67rem;font-weight:700;'
                'text-transform:uppercase;letter-spacing:0.12em;'
                'margin-bottom:10px;">Evaluation Config</div>', unsafe_allow_html=True)

    k_val = st.slider("Chunks to retrieve (k)", 1, 10, 5, key="eval_k")
    fast_rel = st.toggle(
        "Fast relevance (keyword-match)",
        value=True,
        help="Use keyword matching instead of LLM calls for chunk relevance scoring. "
             "Recommended for free-tier Groq (saves ~3 000 tokens per question).",
    )

    delay_default = 15 if fast_rel else 40
    delay_val = st.number_input(
        "Delay between questions (s)",
        min_value=0, max_value=120,
        value=delay_default,
        step=5,
        key="eval_delay",
        help="Seconds to wait between questions. Protects the 8K tokens/min free-tier "
             "limit. Recommended: 15 s (fast) or 40 s (LLM relevance).",
    )

    est_secs = len(load_test_cases()) * int(delay_val)
    if est_secs > 0:
        m, s = divmod(est_secs, 60)
        st.caption(f"Estimated run time: {m}m {s}s")

    st.markdown("<br>", unsafe_allow_html=True)
    run_eval_btn = st.button("▶  Run Evaluation", use_container_width=True)

    st.markdown("""
    <hr style="border:none;border-top:1px solid rgba(255,255,255,0.07);margin:12px 0;">
    <div style="font-size:0.72rem;color:#3E6E8A;line-height:1.6;padding:8px;">
        <strong style="color:#5BAADC;">How it works</strong><br>
        Each test question is answered by the RAG pipeline. An LLM judge
        compares the answer to the reference on a 1–5 scale.<br><br>
        <strong style="color:#5BAADC;">MRR</strong> — Mean Reciprocal Rank<br>
        <strong style="color:#5BAADC;">NDCG</strong> — Normalised Discounted Cumulative Gain<br><br>
        <strong style="color:#E67E22;">Free-tier Groq limits</strong><br>
        30 RPM &nbsp;•&nbsp; 8K TPM &nbsp;•&nbsp; 1K RPD<br>
        Use fast relevance + 15 s delay to stay safely under limits.
    </div>
    """, unsafe_allow_html=True)

    test_cases = load_test_cases()
    if test_cases:
        st.markdown(
            f'<div style="text-align:center;color:#3E6E8A;font-size:0.75rem;'
            f'margin-top:8px;">{len(test_cases)} test cases loaded</div>',
            unsafe_allow_html=True,
        )


# ── Run evaluation ────────────────────────────────────────────────────────────

if run_eval_btn:
    cmd = [sys.executable, "eval_runner.py", "--k", str(k_val), "--delay", str(int(delay_val))]
    if fast_rel:
        cmd.append("--fast-relevance")

    mode_str  = "keyword" if fast_rel else "LLM"
    m, s = divmod(len(load_test_cases()) * int(delay_val), 60)
    prog_placeholder = st.empty()
    prog_placeholder.info(
        f"⏳ Running evaluation — k={k_val}, relevance={mode_str}, "
        f"delay={int(delay_val)}s/question.  "
        f"Estimated time: {m}m {s}s (Groq free-tier rate limiting active)."
    )

    result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")
    prog_placeholder.empty()

    if result.returncode == 0:
        st.success("✅ Evaluation complete! Results loaded below.")
        load_results.clear()
    else:
        st.error("Evaluation failed. See details below.")
        with st.expander("Error output"):
            st.code(result.stderr or result.stdout)


# ── Load data ─────────────────────────────────────────────────────────────────

df, summary = load_results()

# ── Page header ───────────────────────────────────────────────────────────────

run_ts = ""
if summary:
    try:
        run_ts = datetime.fromisoformat(summary["run_at"]).strftime("%b %d, %Y  %H:%M")
    except Exception:
        run_ts = summary.get("run_at", "")

st.markdown(f"""
<div class="eval-title">
    <div class="eval-title-icon">📊</div>
    <div>
        <div class="eval-title-text">RAG Evaluation Dashboard</div>
        <div class="eval-title-sub">
            {"Last run: " + run_ts if run_ts else "No evaluation results found — run an evaluation from the sidebar."}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── No data state ─────────────────────────────────────────────────────────────

if df is None or summary is None:
    st.markdown("""
    <div style="text-align:center;padding:60px 24px;color:#8BACC0;">
        <div style="font-size:3rem;margin-bottom:14px;">📋</div>
        <div style="font-size:1.1rem;font-weight:600;color:#2C4A62;margin-bottom:8px;">
            No evaluation results yet
        </div>
        <div style="font-size:0.875rem;max-width:450px;margin:0 auto;line-height:1.7;">
            Click <strong>▶ Run Evaluation</strong> in the sidebar to evaluate the RAG
            pipeline against the test questions in <code>test.jsonl</code>.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ── Summary metric cards ──────────────────────────────────────────────────────

st.markdown('<div class="section-header">Summary Metrics</div>', unsafe_allow_html=True)
c1, c2, c3, c4, c5 = st.columns(5)

def _metric_card(col, label: str, value: str, sub: str):
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)

_metric_card(c1, "MRR",   f"{summary['mrr']:.3f}",   "Mean Reciprocal Rank")
_metric_card(c2, f"NDCG@{summary['k']}", f"{summary['ndcg_at_k']:.3f}", "Norm. Disc. Cum. Gain")
_metric_card(c3, "Judge Score", f"{summary['avg_judge_score']:.2f}",  "Avg / 5.0 (LLM)")
_metric_card(c4, "KW Recall",  f"{summary['avg_keyword_recall']:.0%}", "Avg keyword coverage")
_metric_card(c5, "Queries",   str(summary['n_queries']),               f"k={summary['k']} chunks")

st.markdown("<br>", unsafe_allow_html=True)


# ── Gauge row: MRR & NDCG ────────────────────────────────────────────────────

st.markdown('<div class="section-header">Retrieval Quality Gauges</div>', unsafe_allow_html=True)
g1, g2, g3 = st.columns([1, 1, 1])
g1.plotly_chart(_gauge(summary["mrr"],         "MRR"),                 use_container_width=True)
g2.plotly_chart(_gauge(summary["ndcg_at_k"],   f"NDCG@{summary['k']}"), use_container_width=True)
g3.plotly_chart(_gauge(summary["avg_judge_score"] / 5, "Judge Score (normalised)"), use_container_width=True)


# ── Score distribution ────────────────────────────────────────────────────────

st.markdown('<div class="section-header">Judge Score Distribution</div>', unsafe_allow_html=True)
dist = summary.get("score_distribution", {})
dist_df = pd.DataFrame({
    "Score": [f"{s}★" for s in range(1, 6)],
    "Count": [dist.get(str(s), 0) for s in range(1, 6)],
    "Color": ["#FADBD8", "#FDEBD0", "#FEF9E7", "#D6EAF8", "#D4EFDD"],
})
fig_dist = px.bar(
    dist_df, x="Score", y="Count",
    color="Score",
    color_discrete_sequence=["#E74C3C", "#E67E22", "#F1C40F", "#2E86C1", "#27AE60"],
    text="Count",
    labels={"Score": "Judge Score", "Count": "Number of Questions"},
    title="How many questions received each judge score",
)
fig_dist.update_traces(textposition="outside")
fig_dist.update_layout(
    showlegend=False,
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font_family="Inter",
    height=300,
    margin=dict(l=10, r=10, t=40, b=10),
    title_font_size=13,
    title_font_color="#6B8FA8",
)
st.plotly_chart(fig_dist, use_container_width=True)


# ── Per-question charts ───────────────────────────────────────────────────────

st.markdown('<div class="section-header">Per-Question Breakdown</div>', unsafe_allow_html=True)

# Short labels for axes
df["short_q"] = df["question"].str[:55] + "…"
df["score_color"] = df["judge_score"].map(lambda s: _score_color(s)[0])

col_left, col_right = st.columns(2)

# Judge scores
fig_judge = px.bar(
    df.sort_values("judge_score"),
    x="judge_score", y="short_q",
    orientation="h",
    color="judge_score",
    color_continuous_scale=["#E74C3C", "#E67E22", "#F1C40F", "#2E86C1", "#27AE60"],
    range_color=[1, 5],
    labels={"judge_score": "Score (1–5)", "short_q": ""},
    title="LLM Judge Score per Question",
    text="judge_score",
)
fig_judge.update_traces(textposition="outside")
fig_judge.update_layout(
    height=max(300, len(df) * 28),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font_family="Inter",
    coloraxis_showscale=False,
    margin=dict(l=10, r=30, t=40, b=10),
    title_font_size=13,
    title_font_color="#6B8FA8",
    yaxis_tickfont_size=11,
)
col_left.plotly_chart(fig_judge, use_container_width=True)

# Keyword recall
fig_kw = px.bar(
    df.sort_values("keyword_recall"),
    x="keyword_recall", y="short_q",
    orientation="h",
    color="keyword_recall",
    color_continuous_scale=["#E74C3C", "#F1C40F", "#27AE60"],
    range_color=[0, 1],
    labels={"keyword_recall": "Recall (0–1)", "short_q": ""},
    title="Keyword Recall per Question",
    text=df["keyword_recall"].map(lambda v: f"{v:.0%}"),
)
fig_kw.update_traces(textposition="outside")
fig_kw.update_layout(
    height=max(300, len(df) * 28),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font_family="Inter",
    coloraxis_showscale=False,
    margin=dict(l=10, r=50, t=40, b=10),
    title_font_size=13,
    title_font_color="#6B8FA8",
    yaxis_tickfont_size=11,
)
col_right.plotly_chart(fig_kw, use_container_width=True)


# ── Scatter: Judge vs Keyword Recall ─────────────────────────────────────────

st.markdown('<div class="section-header">Judge Score vs Keyword Recall</div>', unsafe_allow_html=True)
sc1, sc2 = st.columns([2, 1])

fig_scatter = px.scatter(
    df,
    x="keyword_recall", y="judge_score",
    color="category",
    size=[10] * len(df),
    hover_data={"question": True, "id": True, "short_q": False},
    labels={
        "keyword_recall": "Keyword Recall",
        "judge_score": "LLM Judge Score (1–5)",
        "category": "Category",
    },
    title="Correlation between keyword coverage and judge score",
)
fig_scatter.update_layout(
    height=380,
    plot_bgcolor="#F8FAFC",
    paper_bgcolor="rgba(0,0,0,0)",
    font_family="Inter",
    margin=dict(l=10, r=10, t=40, b=10),
    title_font_size=13,
    title_font_color="#6B8FA8",
    xaxis=dict(range=[-0.05, 1.05], tickformat=".0%", gridcolor="#E8EEF4"),
    yaxis=dict(range=[0.5, 5.5], dtick=1, gridcolor="#E8EEF4"),
)
sc1.plotly_chart(fig_scatter, use_container_width=True)

# Per-category stats table
per_cat = summary.get("per_category", {})
if per_cat:
    cat_df = pd.DataFrame([
        {
            "Category"  : cat,
            "Questions" : v["n"],
            "Avg Judge" : f"{v['avg_judge']:.2f} / 5",
            "Avg KW Recall": f"{v['avg_kw_recall']:.0%}",
        }
        for cat, v in per_cat.items()
    ])
    sc2.markdown('<div style="padding-top:8px;font-size:0.82rem;font-weight:600;'
                 'color:#3A6B8A;">Category Averages</div>', unsafe_allow_html=True)
    sc2.dataframe(cat_df, use_container_width=True, hide_index=True)


# ── MRR / NDCG breakdown: chunk relevance heatmap ───────────────────────────

st.markdown('<div class="section-header">Chunk Relevance Heatmap (MRR / NDCG input)</div>',
            unsafe_allow_html=True)

# Build matrix: rows = questions, cols = rank 1..k
k = summary["k"]
rel_matrix = []
for _, row in df.iterrows():
    rels = row["chunk_relevances"]
    padded = (rels + [0] * k)[:k]
    rel_matrix.append(padded)

heat_df = pd.DataFrame(
    rel_matrix,
    index=df["id"].tolist(),
    columns=[f"Rank {i+1}" for i in range(k)],
)
fig_heat = px.imshow(
    heat_df,
    color_continuous_scale=["#EBF0F6", "#27AE60"],
    zmin=0, zmax=1,
    labels={"color": "Relevant"},
    title="Green = relevant chunk retrieved at that rank",
    aspect="auto",
)
fig_heat.update_layout(
    height=max(280, len(df) * 22),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font_family="Inter",
    margin=dict(l=10, r=10, t=40, b=10),
    title_font_size=13,
    title_font_color="#6B8FA8",
    coloraxis_showscale=False,
    xaxis_tickfont_size=11,
    yaxis_tickfont_size=11,
)
st.plotly_chart(fig_heat, use_container_width=True)


# ── Detailed results ──────────────────────────────────────────────────────────

st.markdown('<div class="section-header">Detailed Results</div>', unsafe_allow_html=True)

# Filter
cats_available = sorted(df["category"].unique().tolist())
sel_cats = st.multiselect(
    "Filter by category", cats_available, default=cats_available, key="cat_filter"
)
min_score = st.slider("Minimum judge score", 0, 5, 0, key="score_filter")

filtered = df[df["category"].isin(sel_cats) & (df["judge_score"] >= min_score)]
st.caption(f"Showing {len(filtered)} of {len(df)} questions")

for _, row in filtered.iterrows():
    score      = int(row["judge_score"])
    bg, fg     = _score_color(score)
    kw_pct     = f"{row['keyword_recall']:.0%}"
    found_kws  = row.get("keywords_found", [])
    missing_kws= row.get("keywords_missing", [])

    with st.expander(
        f"[{row['id']}] {row['question'][:80]}…  "
        f"  Judge: {score}/5  |  KW: {kw_pct}  |  {row.get('category','')}",
        expanded=False,
    ):
        st.markdown(f"""
        <span class="score-badge" style="background:{bg};color:{fg};">
            Judge Score: {score}/5
        </span>
        &nbsp;
        <span class="score-badge" style="background:#EBF0F6;color:#3A6B8A;">
            Keyword Recall: {kw_pct}
        </span>
        &nbsp;
        <span class="score-badge" style="background:#EBF0F6;color:#3A6B8A;">
            {row.get("category","")}
        </span>
        """, unsafe_allow_html=True)

        t1, t2 = st.tabs(["📝 Answers", "🔑 Keywords & Sources"])

        with t1:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Reference Answer**")
                st.markdown(
                    f'<div style="background:#F5F8FC;border:1px solid #D8E4EF;border-left:3px solid'
                    f' #27AE60;border-radius:0 8px 8px 0;padding:10px 14px;font-size:0.85rem;'
                    f'line-height:1.6;">{row["reference_answer"]}</div>',
                    unsafe_allow_html=True,
                )
            with col_b:
                st.markdown("**RAG Answer**")
                st.markdown(
                    f'<div style="background:#F5F8FC;border:1px solid #D8E4EF;border-left:3px solid'
                    f' #2E86C1;border-radius:0 8px 8px 0;padding:10px 14px;font-size:0.85rem;'
                    f'line-height:1.6;">{row["rag_answer"]}</div>',
                    unsafe_allow_html=True,
                )
            st.markdown(
                f'<div style="margin-top:10px;padding:8px 12px;background:#FDFBF0;'
                f'border:1px solid #F0E68C;border-radius:8px;font-size:0.8rem;color:#7D6608;">'
                f'💬 <strong>Judge reasoning:</strong> {row.get("judge_reasoning","—")}</div>',
                unsafe_allow_html=True,
            )

        with t2:
            kw_col, src_col = st.columns(2)
            with kw_col:
                st.markdown("**Keywords found** ✅")
                if found_kws:
                    st.markdown(" ".join(
                        f'<span style="background:#D4EFDD;color:#1A5C1A;padding:2px 8px;'
                        f'border-radius:10px;font-size:0.75rem;margin:2px;">{kw}</span>'
                        for kw in found_kws
                    ), unsafe_allow_html=True)
                else:
                    st.caption("None")
                st.markdown("**Keywords missing** ❌")
                if missing_kws:
                    st.markdown(" ".join(
                        f'<span style="background:#FADBD8;color:#922B21;padding:2px 8px;'
                        f'border-radius:10px;font-size:0.75rem;margin:2px;">{kw}</span>'
                        for kw in missing_kws
                    ), unsafe_allow_html=True)
                else:
                    st.caption("None — full recall!")

            with src_col:
                st.markdown("**Retrieved sources**")
                sources = row.get("retrieved_sources", [])
                rel_scores = row.get("chunk_relevances", [])
                for j, src in enumerate(sources):
                    rel = rel_scores[j] if j < len(rel_scores) else "–"
                    icon = "🟢" if rel == 1 else "🔴"
                    st.markdown(
                        f'{icon} `{src.get("filename","?")}` '
                        f'Slide {src.get("slide","?")}  — {src.get("client","?")}',
                    )


# ── Export ────────────────────────────────────────────────────────────────────

st.markdown("<br>", unsafe_allow_html=True)
with open(RESULTS_FILE, encoding="utf-8") as fh:
    raw_results = fh.read()
st.download_button(
    label="⬇  Export full results (JSONL)",
    data=raw_results,
    file_name=f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl",
    mime="application/json",
)
