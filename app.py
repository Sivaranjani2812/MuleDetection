"""
app.py  –  Mule Account Detection Dashboard
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─────────────────────────────────────────
# Page config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Mule Account Detection",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background: #0a0e1a; color: #e2e8f0; }

.metric-card {
    background: linear-gradient(135deg, #1a2035 0%, #1e2d40 100%);
    border: 1px solid #2d4a6b;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-2px); }
.metric-title { font-size: 11px; font-weight: 600; color: #64748b; text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 8px; }
.metric-value { font-family: 'Space Mono', monospace; font-size: 32px; font-weight: 700; }
.metric-red   { color: #f87171; }
.metric-yellow{ color: #fbbf24; }
.metric-green { color: #34d399; }
.metric-blue  { color: #60a5fa; }

.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    font-weight: 700;
    color: #60a5fa;
    text-transform: uppercase;
    letter-spacing: 2px;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 8px;
    margin-bottom: 20px;
}

.risk-badge-high   { background:#7f1d1d; color:#fca5a5; padding:2px 10px; border-radius:20px; font-size:12px; font-weight:600; }
.risk-badge-medium { background:#78350f; color:#fcd34d; padding:2px 10px; border-radius:20px; font-size:12px; font-weight:600; }
.risk-badge-low    { background:#064e3b; color:#6ee7b7; padding:2px 10px; border-radius:20px; font-size:12px; font-weight:600; }

.stDataFrame { border-radius: 8px; overflow: hidden; }
div[data-testid="stSidebar"] { background: #0d1526; border-right: 1px solid #1e3a5f; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────
@st.cache_data
def load_data():
    df_txn   = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    df_score = pd.read_csv("data/scored_accounts.csv")
    df_fi    = pd.read_csv("data/feature_importance.csv", index_col=0)
    df_meta  = pd.read_csv("data/account_meta.csv")
    return df_txn, df_score, df_fi, df_meta

@st.cache_resource
def load_models():
    with open("models/graph.pkl",  "rb") as f: graphs   = pickle.load(f)
    with open("models/rf_model.pkl","rb") as f: model    = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f: scaler   = pickle.load(f)
    with open("models/features.pkl","rb") as f: feat_cols = pickle.load(f)
    return graphs, model, scaler, feat_cols

df_txn, df_score, df_fi, df_meta = load_data()
graphs, model, scaler, feat_cols = load_models()
G_dir   = graphs["directed"]
G_undir = graphs["undirected"]

# ─────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🕵️ Mule Detector")
    st.markdown("---")
    risk_filter = st.multiselect(
        "Filter by Risk Level",
        options=["🔴 High", "🟡 Medium", "🟢 Low"],
        default=["🔴 High", "🟡 Medium"]
    )
    score_threshold = st.slider("Risk Score Threshold", 0.0, 1.0, 0.70, 0.05)
    top_n = st.slider("Top N Suspicious Accounts", 5, 30, 10)
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    **Graph-based ML system** that detects mule accounts by analyzing transaction networks.
    
    - 🔵 Graph Features (NetworkX)
    - 🤖 Random Forest Classifier
    - 📊 Plotly Visualizations
    """)

# ─────────────────────────────────────────
# Title
# ─────────────────────────────────────────
st.markdown("""
<div style='padding: 24px 0 8px 0;'>
  <span style='font-family:Space Mono,monospace; font-size:28px; font-weight:700; color:#60a5fa;'>
    🕵️ MULE ACCOUNT DETECTION
  </span><br>
  <span style='color:#64748b; font-size:14px;'>Graph-Based Financial Crime Intelligence System</span>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ─────────────────────────────────────────
# KPI Row
# ─────────────────────────────────────────
total_accounts  = len(df_score)
high_risk       = (df_score["risk_score"] >= score_threshold).sum()
medium_risk     = ((df_score["risk_score"] >= 0.40) & (df_score["risk_score"] < score_threshold)).sum()
total_txns      = len(df_txn)
flagged_money   = df_txn[df_txn["sender"].isin(
    df_score.loc[df_score["risk_score"] >= score_threshold, "account_id"])]["amount"].sum()

c1, c2, c3, c4, c5 = st.columns(5)
metrics = [
    (c1, "Total Accounts",   total_accounts,           "metric-blue",   ""),
    (c2, "🔴 High Risk",     high_risk,                "metric-red",    ""),
    (c3, "🟡 Medium Risk",   medium_risk,              "metric-yellow", ""),
    (c4, "Total Transactions",total_txns,              "metric-blue",   ""),
    (c5, "Flagged Volume",   f"₹{flagged_money:,.0f}", "metric-red",    ""),
]
for col, title, val, cls, _ in metrics:
    with col:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-title">{title}</div>
          <div class="metric-value {cls}">{val}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────
# Row 2: Risk Distribution + Feature Importance
# ─────────────────────────────────────────
col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.markdown('<div class="section-header">Risk Score Distribution</div>', unsafe_allow_html=True)
    fig_hist = px.histogram(
        df_score, x="risk_score", nbins=30,
        color_discrete_sequence=["#3b82f6"],
        labels={"risk_score": "Risk Score", "count": "Accounts"}
    )
    fig_hist.add_vline(x=score_threshold, line_dash="dash", line_color="#f87171",
                       annotation_text=f"Threshold {score_threshold}", annotation_font_color="#f87171")
    fig_hist.add_vline(x=0.40, line_dash="dash", line_color="#fbbf24",
                       annotation_text="0.40", annotation_font_color="#fbbf24")
    fig_hist.update_layout(
        plot_bgcolor="#0d1526", paper_bgcolor="#0d1526",
        font_color="#94a3b8", height=300,
        xaxis=dict(gridcolor="#1e3a5f"), yaxis=dict(gridcolor="#1e3a5f"),
        margin=dict(l=0,r=0,t=20,b=0)
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col_right:
    st.markdown('<div class="section-header">Top Feature Importances</div>', unsafe_allow_html=True)
    top_fi = df_fi.head(10)
    fig_fi = px.bar(
        top_fi.reset_index(), x="importance", y="index",
        orientation="h", color="importance",
        color_continuous_scale=["#1e3a5f","#3b82f6","#60a5fa"],
        labels={"index":"Feature","importance":"Importance"}
    )
    fig_fi.update_layout(
        plot_bgcolor="#0d1526", paper_bgcolor="#0d1526",
        font_color="#94a3b8", height=300,
        showlegend=False, coloraxis_showscale=False,
        yaxis=dict(autorange="reversed", gridcolor="#1e3a5f"),
        xaxis=dict(gridcolor="#1e3a5f"),
        margin=dict(l=0,r=0,t=20,b=0)
    )
    st.plotly_chart(fig_fi, use_container_width=True)

# ─────────────────────────────────────────
# Row 3: Transaction Network Graph
# ─────────────────────────────────────────
st.markdown('<div class="section-header">Transaction Network (Top Suspicious Cluster)</div>',
            unsafe_allow_html=True)

@st.cache_data
def build_network_fig(top_n, threshold):
    top_accounts = df_score.nlargest(top_n, "risk_score")["account_id"].tolist()
    # Expand 1-hop
    neighbors = set(top_accounts)
    for acc in top_accounts:
        if acc in G_undir:
            neighbors.update(list(G_undir.neighbors(acc))[:5])
    sub = G_undir.subgraph(list(neighbors))

    pos = nx.spring_layout(sub, seed=42, k=2.5)
    risk_map = df_score.set_index("account_id")["risk_score"].to_dict()

    edge_x, edge_y = [], []
    for u, v in sub.edges():
        x0,y0 = pos[u]; x1,y1 = pos[v]
        edge_x += [x0,x1,None]; edge_y += [y0,y1,None]

    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode="lines",
                            line=dict(width=0.7, color="#2d4a6b"),
                            hoverinfo="none")

    node_x, node_y, node_color, node_size, node_text = [], [], [], [], []
    for node in sub.nodes():
        x,y = pos[node]
        node_x.append(x); node_y.append(y)
        score = risk_map.get(node, 0)
        node_color.append(score)
        node_size.append(10 + score * 30)
        node_text.append(f"{node}<br>Risk: {score:.2%}")

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=[n for n in sub.nodes()],
        textposition="top center",
        textfont=dict(size=8, color="#94a3b8"),
        hovertext=node_text, hoverinfo="text",
        marker=dict(
            size=node_size, color=node_color,
            colorscale=[[0,"#1e3a5f"],[0.4,"#fbbf24"],[1,"#f87171"]],
            cmin=0, cmax=1,
            colorbar=dict(title=dict(text="Risk Score", font=dict(color="#94a3b8")),
                tickfont=dict(color="#94a3b8")),
            line=dict(width=1.5, color="#0a0e1a")
        )
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        showlegend=False, hovermode="closest",
        plot_bgcolor="#0d1526", paper_bgcolor="#0d1526",
        font_color="#94a3b8", height=500,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=0,r=0,t=0,b=0)
    )
    return fig

fig_net = build_network_fig(top_n, score_threshold)
st.plotly_chart(fig_net, use_container_width=True)

# ─────────────────────────────────────────
# Row 4: Suspicious Accounts Table + Channel Analysis
# ─────────────────────────────────────────
col_tbl, col_chan = st.columns([1.6, 1])

with col_tbl:
    st.markdown('<div class="section-header">Suspicious Accounts</div>', unsafe_allow_html=True)
    display_cols = ["account_id","risk_score","risk_label","between_cent",
                    "degree_cent","sent_count","total_sent","total_recv"]
    filtered = df_score[df_score["risk_label"].isin(risk_filter)][display_cols]\
                   .sort_values("risk_score", ascending=False).head(20)
    filtered["risk_score"] = filtered["risk_score"].map("{:.2%}".format)
    filtered["total_sent"] = filtered["total_sent"].map("₹{:,.0f}".format)
    filtered["total_recv"] = filtered["total_recv"].map("₹{:,.0f}".format)
    filtered["between_cent"] = filtered["between_cent"].map("{:.4f}".format)
    filtered["degree_cent"]  = filtered["degree_cent"].map("{:.4f}".format)
    filtered = filtered.rename(columns={
        "account_id":"Account","risk_score":"Risk Score","risk_label":"Level",
        "between_cent":"Betweenness","degree_cent":"Degree Centrality",
        "sent_count":"Txns Sent","total_sent":"Total Sent","total_recv":"Total Received"
    })
    st.dataframe(filtered, use_container_width=True, height=400,
                 hide_index=True)

with col_chan:
    st.markdown('<div class="section-header">Volume by Channel</div>', unsafe_allow_html=True)
    ch = df_txn.groupby("channel")["amount"].sum().reset_index()
    fig_ch = px.pie(ch, values="amount", names="channel",
                    color_discrete_sequence=["#3b82f6","#60a5fa","#93c5fd","#1d4ed8","#1e40af"],
                    hole=0.55)
    fig_ch.update_traces(textfont_size=11, textfont_color="#e2e8f0",
                         marker=dict(line=dict(color="#0a0e1a", width=2)))
    fig_ch.update_layout(
        plot_bgcolor="#0d1526", paper_bgcolor="#0d1526",
        font_color="#94a3b8", height=400, showlegend=True,
        legend=dict(font=dict(color="#94a3b8")),
        margin=dict(l=0,r=0,t=0,b=0)
    )
    st.plotly_chart(fig_ch, use_container_width=True)

# ─────────────────────────────────────────
# Row 5: Transaction Timeline
# ─────────────────────────────────────────
st.markdown('<div class="section-header">Transaction Volume Over Time (Mule vs Normal)</div>',
            unsafe_allow_html=True)

mule_ids = df_score[df_score["risk_score_num"] if "risk_score_num" in df_score.columns
                     else df_score["predicted_mule"] == 1]["account_id"].tolist() \
    if "predicted_mule" in df_score.columns else \
    df_score[df_score["risk_label"] == "🔴 High"]["account_id"].tolist()

df_txn["is_mule_txn"] = df_txn["sender"].isin(mule_ids)
df_txn["week"] = df_txn["timestamp"].dt.to_period("W").astype(str)

timeline = df_txn.groupby(["week","is_mule_txn"])["amount"].sum().reset_index()
timeline["Type"] = timeline["is_mule_txn"].map({True:"🔴 Mule", False:"🟢 Normal"})

fig_tl = px.line(timeline, x="week", y="amount", color="Type",
                 color_discrete_map={"🔴 Mule":"#f87171","🟢 Normal":"#34d399"},
                 labels={"amount":"Total Amount (₹)","week":"Week"})
fig_tl.update_layout(
    plot_bgcolor="#0d1526", paper_bgcolor="#0d1526",
    font_color="#94a3b8", height=280,
    xaxis=dict(gridcolor="#1e3a5f"), yaxis=dict(gridcolor="#1e3a5f"),
    legend=dict(font=dict(color="#94a3b8")),
    margin=dict(l=0,r=0,t=10,b=0)
)
st.plotly_chart(fig_tl, use_container_width=True)

# ─────────────────────────────────────────
# Footer
# ─────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#334155; font-size:12px; padding: 8px 0;'>
  🕵️ Mule Account Detection System &nbsp;|&nbsp; Graph ML + Random Forest &nbsp;|&nbsp; Built with NetworkX · Scikit-learn · Streamlit
</div>
""", unsafe_allow_html=True)
