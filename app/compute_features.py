import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime

# Add app to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../'))
from app.database import engine

def compute_and_save_features():
    """
    Features / Profiles Pipeline:
    1. Fetches historical + live scored transactions.
    2. Discovers dynamic artifacts from the database.
    3. Computes time gaps, rolling window profiles (7d, 30d, 90d, 24h) and custom artifacts.
    4. Persists the fully-computed feature matrix to the 'features' table in PostgreSQL.
    """
    print("🚀 Starting Feature / Profile Computation Pipeline...")
    
    # 1. Fetch Transactions
    print("📥 Fetching historical + live scored transactions...")
    query = """
        WITH combined AS (
            -- 1. Baseline Historical Transactions
            SELECT 
                customer_id, 
                amount, 
                merchant, 
                merchant_category, 
                transaction_date, 
                is_active_vpn, 
                is_international, 
                is_fraud
            FROM transactions
            
            UNION ALL
            
            -- 2. Live Scored Transactions from FastAPI /score endpoint
            SELECT 
                customer_id, 
                amount, 
                merchant, 
                merchant_category, 
                transaction_date, 
                is_active_vpn, 
                is_international,
                CASE 
                    WHEN results->>'final_action' = 'BLOCK' THEN 1
                    WHEN final_score >= 0.85 THEN 1
                    ELSE 0
                END AS is_fraud
            FROM transaction_scores
        )
        SELECT * FROM combined ORDER BY transaction_date ASC;
    """
    df = pd.read_sql(query, engine)
    
    if len(df) < 50:
        raise ValueError(f"Insufficient transaction volume to compute features ({len(df)} records). Minimum 50 required.")
        
    df['transaction_date'] = pd.to_datetime(df['transaction_date'])
    
    # 2. Fetch Custom Dynamic Artifacts
    print("🔍 Fetching Dynamic Artifact Definitions...")
    try:
        artifacts = pd.read_sql("SELECT name, lookback_hours, aggregation FROM artifacts", engine)
    except Exception:
        artifacts = pd.DataFrame()
        
    print(f"   Found {len(artifacts)} dynamic artifacts.")
    
    # 3. Feature Engineering & Rolling Window Profiles
    print("⚙️ Computing behavioral features and rolling window profiles...")
    df = df.sort_values(by=['customer_id', 'transaction_date']).reset_index(drop=True)
    
    # Base features
    df['hour_of_day'] = df['transaction_date'].dt.hour
    df['is_night_txn'] = (df['hour_of_day'] < 5).astype(int)
    
    high_risk = ['Luxury Goods', 'Financial Services', 'Gaming']
    df['is_high_risk_category'] = df['merchant_category'].isin(high_risk).astype(int)
    
    # Time gap between transactions per customer
    df['minutes_since_last_txn_clean'] = df.groupby('customer_id')['transaction_date'].diff().dt.total_seconds() / 60.0
    df['minutes_since_last_txn_clean'] = df['minutes_since_last_txn_clean'].fillna(99999.0)
    
    # Vectorized Rolling Window Stats per Customer using Prefix Sums
    def compute_rolling(df, window_days):
        """Vectorized rolling window stats per customer using prefix sums. O(n) per customer."""
        n = len(df)
        counts = np.zeros(n); sums = np.zeros(n)
        avgs = np.zeros(n);   stds = np.zeros(n)
        window_ns = int(window_days * 86400 * 1e9)
        for _, grp in df.groupby('customer_id'):
            idx    = grp.index.values
            dates  = grp['transaction_date'].values.astype('datetime64[ns]').astype(np.int64)
            amts   = grp['amount'].values.astype(float)
            nc     = len(idx)
            cutoffs = dates - window_ns
            starts  = np.searchsorted(dates, cutoffs, side='left')
            ends    = np.arange(nc)                     # closed='left': exclude current row
            ps      = np.concatenate([[0.0], np.cumsum(amts)])
            ps2     = np.concatenate([[0.0], np.cumsum(amts ** 2)])
            cnt = np.maximum(ends - starts, 0).astype(float)
            w_sum = ps[ends] - ps[starts]
            w_sum = np.where(cnt > 0, w_sum, 0.0)
            w_sum2 = ps2[ends] - ps2[starts]
            avg = np.where(cnt > 0, w_sum / np.maximum(cnt, 1), 0.0)
            var = np.where(cnt > 1,
                           (w_sum2 - w_sum**2 / np.maximum(cnt, 1)) / np.maximum(cnt - 1, 1),
                           0.0)
            counts[idx] = cnt;  sums[idx] = w_sum
            avgs[idx]   = avg;  stds[idx] = np.sqrt(np.maximum(var, 0.0))
        return counts, sums, avgs, stds

    for label, days in [('7days', 7), ('30days', 30), ('90days', 90)]:
        c, s, a, sd = compute_rolling(df, days)
        df[f'last{label}_txn_count']  = c
        df[f'last{label}_amount_sum'] = s
        df[f'last{label}_amount_avg'] = a
        df[f'last{label}_amount_std'] = sd

    # 24-hour velocity
    c24, _, _, _ = compute_rolling(df, 1)
    df['txn_count_24h'] = c24

    # Velocity Acceleration
    df['velocity_acceleration_24h'] = np.where(df['last30days_txn_count'] > 0,
                                               df['txn_count_24h'] / (df['last30days_txn_count'] / 30.0),
                                               0.0)

    # 4. Behavioral Features (Z-Score & Gap Volatility)
    df['amount_z_score'] = np.where(
        (df['last90days_txn_count'] > 5) & (df['last90days_amount_std'] > 0),
        (df['amount'] - df['last90days_amount_avg']) / df['last90days_amount_std'],
        0.0
    )

    df['gap_volatility_5tx_clean'] = (
        df.groupby('customer_id')['minutes_since_last_txn_clean']
          .transform(lambda x: x.rolling(window=5, min_periods=2).std())
          .fillna(0.0)
    )

    df['merchant_code'] = df['merchant_category'].astype('category').cat.codes
    df['merchant_diversity_7d'] = (
        df.groupby('customer_id')['merchant_code']
          .transform(lambda x: x.rolling(window=10, min_periods=1).apply(lambda w: len(np.unique(w)), raw=True))
          .fillna(1)
    )

    # 5. Dynamic Artifacts
    dynamic_cols = []
    for _, art_row in artifacts.iterrows():
        art_name   = art_row['name']
        art_hours  = float(art_row['lookback_hours'])
        art_days   = art_hours / 24.0
        agg        = art_row['aggregation'].upper()
        c, s, a, _ = compute_rolling(df, art_days)
        if agg == 'COUNT':
            df[art_name] = c
        elif agg == 'SUM':
            df[art_name] = s
        elif agg == 'AVG':
            df[art_name] = a
        elif agg == 'MAX':
            df[art_name] = (
                df.groupby('customer_id')['amount']
                  .transform(lambda x: x.rolling(window=max(1, int(art_days * 24)), min_periods=1).max())
                  .fillna(0.0)
            )
        dynamic_cols.append(art_name)

    # Clean boolean & datetime columns for PostgreSQL storage
    df['is_active_vpn'] = df['is_active_vpn'].astype(int)
    df['is_international'] = df['is_international'].astype(int)

    # 6. Save to 'features' table in PostgreSQL
    print(f"💾 Saving {len(df):,} computed feature records to 'features' table...")
    # Overwrite features table with fresh compute
    df.to_sql('features', engine, if_exists='replace', index=False, chunksize=10000)
    
    summary = {
        "computed_at": datetime.utcnow().isoformat(),
        "total_records": len(df),
        "total_features": len(df.columns),
        "dynamic_artifacts": dynamic_cols
    }
    print(f"✅ Features pipeline complete: {summary}")
    return summary

if __name__ == "__main__":
    compute_and_save_features()
