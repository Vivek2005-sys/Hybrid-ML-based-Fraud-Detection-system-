"""Run evaluation using PostgreSQL database:
Evaluates Rules Only, Standalone XGBoost, Naive Hybrid, and Smart Corroborated Hybrid.
"""
import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
import psycopg2
from sklearn.metrics import average_precision_score as AP

print("Fetching test dataset from PostgreSQL...", flush=True)

query = """
SELECT 
    tf.*, 
    COALESCE(t.merchant, 'Unknown Merchant') as merchant
FROM training_features tf
LEFT JOIN transactions t ON tf.transaction_id = t.id
ORDER BY tf.transaction_date ASC;
"""

raw_conn = psycopg2.connect(
    dbname='fraud_db',
    user='fraud_user',
    password='securepassword',
    host='localhost',
    port=5433
)
df = pd.read_sql(query, raw_conn)
raw_conn.close()

print(f"Loaded {len(df):,} records into memory.", flush=True)

df['t'] = pd.to_datetime(df.transaction_date)
n = len(df)
cut = int(n * 0.8)

# Load model & feature columns
meta_path = 'model_training/xgb_fraud_model_metadata.json' if os.path.exists('model_training/xgb_fraud_model_metadata.json') else 'ml_features/model_metadata.json'
meta = json.load(open(meta_path))
cols = meta['feature_cols']

model_path = 'model_training/xgb_fraud_model.pkl' if os.path.exists('model_training/xgb_fraud_model.pkl') else 'ml_features/champion_model.pkl'
model = joblib.load(model_path)
print(f"Loaded model from {model_path} with {len(cols)} features.", flush=True)

# 30-min window counts and velocity amounts per customer
o = df[['customer_id', 't']].sort_values(['customer_id', 't'], kind='stable').index.values
c = df.customer_id.values[o]
t = df.t.values[o].astype('datetime64[us]').astype(np.int64)
a = df.amount.values[o]

cnt = np.ones(n, int)
tot = a.copy()
anchor = t[0] if n > 0 else 0

for i in range(n):
    if i == 0 or c[i] != c[i-1] or (t[i] - anchor) > 1800 * 10**6:
        anchor = t[i]
    elif t[i] > anchor:
        cnt[i] = cnt[i-1] + 1
        tot[i] = tot[i-1] + a[i]

C = np.empty(n, int)
T = np.empty(n)
C[o] = cnt
T[o] = tot

h = df.t.dt.hour.values
v = df.is_active_vpn.values.astype(bool)
it = df.is_international.values.astype(bool)
am = df.amount.values

rules_data = json.load(open('rules/rules.json'))['rules']
R = {r['name']: r['score'] for r in rules_data}

f = {
    'High_Velocity_Window': C >= 3,
    'Velocity_Amount': T >= 50000,
    'High_Value_Risky_Category': df.merchant_category.isin(["Electronics", "Luxury goods", "Financial Services"]).values & (T >= 5000),
    'VPN_International_Mismatch': v & it,
    'Night_Owl_VPN': v & (h < 5),
    'International_High_Limit': it & (am > 50000),
    'Late_Night_Transaction': (h >= 0) & (h <= 4)
}

rs = np.zeros(n)
for k, m in f.items():
    if k in R:
        rs = np.maximum(rs, np.where(m, R[k] / 100.0, 0))

# Identify hard rules
hard_rule_mask = (T >= 50000) | (it & (am > 50000)) | (df.merchant_category.isin(["Electronics", "Luxury goods", "Financial Services"]).values & (T >= 5000))

# Test Split (Chronological 80/20)
test = df.iloc[cut:]
y = test.is_fraud.values.astype(int)
rs_test = rs[cut:]
hard_test = hard_rule_mask[cut:]
ta = am[cut:]
mer = test.merchant.values

X_test = test[cols].astype(float)
ml = model.predict_proba(X_test)[:, 1]

# 1. Naive Hybrid: max(rule, ml)
hy_naive = np.round(np.maximum(rs_test, ml), 4)

# 2. Smart Hybrid (Dual-Signal Arbitration matching app/main.py):
# Hard rules strictly trigger (or max with ML)
# Soft rules require ML corroboration (ml >= 0.15) to prevent false alarms
hy_smart = np.where(
    hard_test,
    np.maximum(rs_test, ml),
    np.where(
        (rs_test >= 0.30) & (ml >= 0.15),
        np.maximum(rs_test, ml),
        ml
    )
)
hy_smart = np.round(hy_smart, 4)

print("\n" + "="*85)
print(f"TEST SET SUMMARY (Chronological 80/20 Cut = {len(y):,} records)")
print(f"Total Fraud: {y.sum():,} ({y.mean():.3%}) | Total Fraud Value: Rs {ta[y==1].sum():,.0f}")
print("="*85)

def rep(name, s, thr=0.30):
    p = s >= thr
    Y = (y == 1)
    tp = (p & Y).sum()
    fp = (p & ~Y).sum()
    fn = (~p & Y).sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(Y.sum(), 1)
    fpr = fp / max((~Y).sum(), 1)
    pr_auc = AP(y, s)
    caught_val = ta[p & Y].sum()
    total_val = ta[Y].sum()
    val_pct = caught_val / max(total_val, 1)
    
    print(f"{name:32} | TP={tp:>5} | FP={fp:>6} | FN={fn:>4} | Prec={prec:6.2%} | Rec={rec:6.2%} | FPR={fpr:6.3%} | PR-AUC={pr_auc:.3f} | Value=Rs {caught_val:>10,.0f} ({val_pct:5.1%})")

print("\n--- RESULTS AT PRODUCTION DECISION THRESHOLD (0.30) ---")
rep('Traditional Rules Only', rs_test, 0.30)
rep('Standalone XGBoost AI', ml, 0.30)
rep('Naive Hybrid (Unfiltered max)', hy_naive, 0.30)
print("-" * 85)
rep('FraudShield (Smart Hybrid)', hy_smart, 0.30)
print("-" * 85)
