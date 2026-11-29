import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import json
import os
import sys
from datetime import datetime

# Add app to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../'))
from app.database import engine

def train_champion_model():
    print(" Starting XGBoost Continuous Training Pipeline...")
    
    # 1. Check if the dedicated 'features' table exists and has data
    features_table_ready = False
    try:
        count_check = pd.read_sql("SELECT COUNT(*) as cnt FROM features", engine)
        if count_check['cnt'].iloc[0] >= 50:
            features_table_ready = True
    except Exception:
        features_table_ready = False

    if features_table_ready:
        print("✅ Found precomputed 'features' table. Loading directly from 'features'...")
        df = pd.read_sql("SELECT * FROM features ORDER BY transaction_date ASC", engine)
        df['transaction_date'] = pd.to_datetime(df['transaction_date'])
        
        # Discover dynamic columns from artifacts
        try:
            artifacts = pd.read_sql("SELECT name FROM artifacts", engine)
            dynamic_cols = artifacts['name'].tolist()
        except Exception:
            dynamic_cols = []
    else:
        print("⚠️ Precomputed 'features' table not found or empty. Computing on the fly...")
        from app.compute_features import compute_and_save_features
        compute_and_save_features()
        df = pd.read_sql("SELECT * FROM features ORDER BY transaction_date ASC", engine)
        df['transaction_date'] = pd.to_datetime(df['transaction_date'])
        try:
            artifacts = pd.read_sql("SELECT name FROM artifacts", engine)
            dynamic_cols = artifacts['name'].tolist()
        except Exception:
            dynamic_cols = []

    # 2. Model Training (XGBoost) with Temporal Split
    print("Training XGBoost Classifier...")
    
    # Define exact feature columns we just generated
    base_cols = [
        'amount', 'is_active_vpn', 'is_international',
        'minutes_since_last_txn_clean', 'gap_volatility_5tx_clean', 'amount_z_score', 'merchant_diversity_7d',
        'hour_of_day', 'is_night_txn', 'is_high_risk_category',
        'last7days_txn_count', 'last7days_amount_avg', 'last7days_amount_sum', 'last7days_amount_std',
        'last30days_txn_count', 'last30days_amount_avg', 'last30days_amount_sum', 'last30days_amount_std',
        'last90days_txn_count', 'last90days_amount_avg'
    ]
    
    dynamic_cols = artifacts['name'].tolist() if not artifacts.empty else []
    feature_cols = base_cols + dynamic_cols
    
    # Temporal Train/Test Split (80% Train, 20% Test) to prevent data leakage
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    X_train = train_df[feature_cols].astype(float)
    y_train = train_df['is_fraud'].astype(int)
    X_test = test_df[feature_cols].astype(float)
    y_test = test_df['is_fraud'].astype(int)
    
    # Handle Extreme Class Imbalance
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    spw = neg_count / pos_count if pos_count > 0 else 1.0
    
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric='logloss',
        scale_pos_weight=spw,
        random_state=42
    )
    
    # Fit with evaluation set
    model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_test, y_test)], verbose=False)
    
    # Validate on Unseen Test Data
    from sklearn.metrics import roc_auc_score, average_precision_score
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)
    print(f"Validation on Unseen Data (Test Set) -> ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")
    
    # 6. Save Model and Metadata
    print("Saving Model & Metadata...")
    
    os.makedirs("./ml_features", exist_ok=True)
    joblib.dump(model, "./ml_features/champion_model.pkl")
    
    metadata = {
        "trained_at": datetime.utcnow().isoformat(),
        "total_records": len(df),
        "fraud_records": int(df['is_fraud'].sum()),
        "feature_cols": feature_cols,
        "dynamic_artifacts_included": len(dynamic_cols)
    }
    
    with open("./ml_features/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"XGBoost Training Complete! Model deployed with {len(feature_cols)} features.")
    return metadata

if __name__ == "__main__":
    train_champion_model()
