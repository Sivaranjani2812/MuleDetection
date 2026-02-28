"""
graph_features.py
─────────────────
Builds a NetworkX graph from transactions, extracts graph features,
trains a Random Forest, and saves model + scored accounts.
"""

import pandas as pd
import numpy as np
import networkx as nx
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────
# 1. Load Data
# ─────────────────────────────────────────
df_txn  = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
df_meta = pd.read_csv("data/account_meta.csv")

print(f"Loaded {len(df_txn)} transactions, {len(df_meta)} accounts")

# ─────────────────────────────────────────
# 2. Build Graph
# ─────────────────────────────────────────
G = nx.DiGraph()   # directed: sender → receiver

for _, row in df_txn.iterrows():
    s, r, amt = row["sender"], row["receiver"], row["amount"]
    if G.has_edge(s, r):
        G[s][r]["weight"]      += amt
        G[s][r]["txn_count"]   += 1
    else:
        G.add_edge(s, r, weight=amt, txn_count=1)

# Also add device-sharing edges on an undirected copy
G_undir = G.to_undirected()

# Device-sharing: accounts using same device get an implicit edge
device_map = df_txn.groupby("device_id")["sender"].apply(list).to_dict()
for dev, accs in device_map.items():
    unique_accs = list(set(accs))
    for i in range(len(unique_accs)):
        for j in range(i+1, len(unique_accs)):
            if not G_undir.has_edge(unique_accs[i], unique_accs[j]):
                G_undir.add_edge(unique_accs[i], unique_accs[j], shared_device=True)

print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# ─────────────────────────────────────────
# 3. Extract Graph Features
# ─────────────────────────────────────────
all_accounts = list(df_meta["account_id"])

# Centrality measures (use undirected for clustering)
degree_cent     = nx.degree_centrality(G_undir)
between_cent    = nx.betweenness_centrality(G_undir, normalized=True)
closeness_cent  = nx.closeness_centrality(G_undir)
clustering_coef = nx.clustering(G_undir)

# In/Out degree from directed graph
in_degree  = dict(G.in_degree())
out_degree = dict(G.out_degree())

# Transaction-level features per account
sent_amounts   = df_txn.groupby("sender")["amount"].agg(["sum","mean","count"]).rename(
    columns={"sum":"total_sent","mean":"avg_sent","count":"sent_count"})
recv_amounts   = df_txn.groupby("receiver")["amount"].agg(["sum","mean","count"]).rename(
    columns={"sum":"total_recv","mean":"avg_recv","count":"recv_count"})

# Rapid withdrawal proxy: std dev of time between transactions (low std = structured)
df_txn_sorted = df_txn.sort_values("timestamp")
time_std = df_txn_sorted.groupby("sender")["timestamp"].apply(
    lambda x: x.diff().dt.total_seconds().std() if len(x) > 1 else 999999
).rename("time_std_seconds")

# Unique devices used
device_count = df_txn.groupby("sender")["device_id"].nunique().rename("unique_devices")

# Build feature dataframe
feat = pd.DataFrame({"account_id": all_accounts})
feat["degree_cent"]    = feat["account_id"].map(degree_cent).fillna(0)
feat["between_cent"]   = feat["account_id"].map(between_cent).fillna(0)
feat["closeness_cent"] = feat["account_id"].map(closeness_cent).fillna(0)
feat["clustering"]     = feat["account_id"].map(clustering_coef).fillna(0)
feat["in_degree"]      = feat["account_id"].map(in_degree).fillna(0)
feat["out_degree"]     = feat["account_id"].map(out_degree).fillna(0)

feat = feat.merge(sent_amounts.reset_index().rename(columns={"sender":"account_id"}),
                  on="account_id", how="left")
feat = feat.merge(recv_amounts.reset_index().rename(columns={"receiver":"account_id"}),
                  on="account_id", how="left")
feat = feat.merge(time_std.reset_index().rename(columns={"sender":"account_id"}),
                  on="account_id", how="left")
feat = feat.merge(device_count.reset_index().rename(columns={"sender":"account_id"}),
                  on="account_id", how="left")
feat = feat.merge(df_meta[["account_id","age_days","kyc_verified","is_mule"]],
                  on="account_id", how="left")

feat = feat.fillna(0)

print(f"Feature matrix: {feat.shape}")

# ─────────────────────────────────────────
# 4. Train ML Model
# ─────────────────────────────────────────
feature_cols = [
    "degree_cent","between_cent","closeness_cent","clustering",
    "in_degree","out_degree",
    "total_sent","avg_sent","sent_count",
    "total_recv","avg_recv","recv_count",
    "time_std_seconds","unique_devices",
    "age_days","kyc_verified"
]

X = feat[feature_cols]
y = feat["is_mule"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

clf = RandomForestClassifier(n_estimators=200, max_depth=8,
                              class_weight="balanced", random_state=42)
clf.fit(X_train_sc, y_train)

y_pred  = clf.predict(X_test_sc)
y_proba = clf.predict_proba(X_test_sc)[:,1]

print("\n── Classification Report ──")
print(classification_report(y_test, y_pred, target_names=["Normal","Mule"]))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

# ─────────────────────────────────────────
# 5. Score ALL Accounts
# ─────────────────────────────────────────
X_all_sc = scaler.transform(X[feature_cols])
feat["risk_score"]  = clf.predict_proba(X_all_sc)[:,1]
feat["risk_label"]  = feat["risk_score"].apply(
    lambda s: "🔴 High" if s >= 0.70 else ("🟡 Medium" if s >= 0.40 else "🟢 Low"))
feat["predicted_mule"] = (feat["risk_score"] >= 0.70).astype(int)

feat.to_csv("data/scored_accounts.csv", index=False)
print(f"\n✅ Scored accounts saved → data/scored_accounts.csv")

# ─────────────────────────────────────────
# 6. Save model artefacts
# ─────────────────────────────────────────
os.makedirs("models", exist_ok=True)
with open("models/rf_model.pkl",  "wb") as f: pickle.dump(clf,    f)
with open("models/scaler.pkl",    "wb") as f: pickle.dump(scaler, f)
with open("models/features.pkl",  "wb") as f: pickle.dump(feature_cols, f)

# Save graph for dashboard
with open("models/graph.pkl", "wb") as f:
    pickle.dump({"directed": G, "undirected": G_undir}, f)

# Feature importance
fi = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
fi.to_csv("data/feature_importance.csv", header=["importance"])
print("✅ Model artefacts saved → models/")
print("\nTop 5 Features:")
print(fi.head())
