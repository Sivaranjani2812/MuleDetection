# 🕵️ Mule Account Detection System

Graph-based ML system to detect money mule accounts in financial transaction networks.

## 🏗 Project Structure
```
mule_detection/
├── data/                    # Generated data (auto-created)
│   ├── transactions.csv     # 500 synthetic transactions
│   ├── account_meta.csv     # 100 accounts (20 mules)
│   ├── scored_accounts.csv  # ML risk scores
│   └── feature_importance.csv
├── models/                  # Saved ML artifacts (auto-created)
│   ├── rf_model.pkl
│   ├── scaler.pkl
│   ├── features.pkl
│   └── graph.pkl
├── generate_data.py         # Step 1: Synthetic data
├── graph_features.py        # Steps 2-5: Graph + ML pipeline
├── app.py                   # Step 6: Streamlit dashboard
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate synthetic data
```bash
mkdir -p data models
python generate_data.py
```

### 3. Build graph + train ML model
```bash
python graph_features.py
```

### 4. Launch dashboard
```bash
streamlit run app.py
```

## 🔬 How It Works

| Step | What Happens |
|------|-------------|
| **Data** | 100 accounts, 500 transactions simulated. 20 accounts are mules — they transact in chains, share devices, and move small amounts rapidly. |
| **Graph** | NetworkX DiGraph where nodes = accounts, edges = money transfers. Device-sharing adds implicit edges. |
| **Features** | Degree centrality, betweenness centrality, clustering coefficient, in/out degree, total sent/received, transaction frequency, device count. |
| **ML Model** | Random Forest (200 trees, class-balanced) trained on graph features. Outputs probability 0–1. |
| **Risk Score** | 🔴 High (≥0.70) · 🟡 Medium (0.40–0.70) · 🟢 Low (<0.40) |

## 📊 Dashboard Features
- **KPI Cards** — Total accounts, high/medium risk counts, flagged money volume
- **Risk Distribution** — Histogram with adjustable threshold
- **Network Graph** — Interactive Plotly network of suspicious cluster
- **Feature Importance** — Top ML features driving detections
- **Account Table** — Sortable/filterable suspicious accounts
- **Channel Analysis** — UPI / NEFT / IMPS / Card / Crypto breakdown
- **Transaction Timeline** — Mule vs normal volume over time
