import numpy as np
from datetime import timedelta
from sqlalchemy import text
from sqlalchemy.orm import Session

def get_observation_snapshot(db: Session, customer_id: int, current_amount: float, current_merchant: str, txn_time):
    """
    Real-time Observation Engine
    Calculates ML features on the fly for incoming transactions and handles Cold Starts gracefully.
    """

    # 1. Define the 90-day cutoff
    cutoff_90d = txn_time - timedelta(days=90)
    query = text("""
        WITH combined_history AS (
            -- 1. Get history from the Python Generator
            SELECT amount, merchant, merchant_category, is_active_vpn, is_international, transaction_date 
            FROM transactions 
            WHERE customer_id = :cust_id 
              AND transaction_date < :time
              AND transaction_date >= :cutoff_90d
            
            UNION ALL
            
            -- 2. Get live history from the Demo /Score Endpoint
            SELECT amount, merchant, merchant_category, is_active_vpn, is_international, transaction_date 
            FROM transaction_scores 
            WHERE customer_id = :cust_id 
              AND transaction_date < :time
              AND transaction_date >= :cutoff_90d
        )
        SELECT amount, merchant, merchant_category, is_active_vpn, is_international, transaction_date 
        FROM combined_history
        ORDER BY transaction_date DESC;
    """)

    # 2. Pass all THREE parameters to the database
    history = db.execute(query, {
        "cust_id": customer_id, 
        "time": txn_time,
        "cutoff_90d": cutoff_90d  
    }).fetchall()
    
    
   # 2. Base Features & Cold Start Defaults (Including Profiles)
    ml_features = {
        'minutes_since_last_txn_clean': 99999.0,
        'amount_z_score': 0.0,
        'gap_volatility_5tx_clean': 0.0,
        'merchant_diversity_7d': 1,
        'hour_of_day': txn_time.hour,
        'is_night_txn': 1 if txn_time.hour < 5 else 0,
        'is_high_risk_category': 1 if current_merchant in ['Luxury Goods', 'Financial Services', 'Gaming'] else 0,
        
        # 7-Day Window Defaults
        'last7days_txn_count': 0,
        'last7days_amount_avg': 0.0,
        'last7days_amount_sum': 0.0,
        'last7days_amount_std': 0.0,
        
        # 30-Day Window Defaults
        'last30days_txn_count': 0,
        'last30days_amount_avg': 0.0,
        'last30days_amount_sum': 0.0,
        'last30days_amount_std': 0.0,
        
        # 90-Day Window Defaults
        'last90days_txn_count': 0,
        'last90days_amount_avg': 0.0,
        'last90days_amount_sum': 0.0,
        'last90days_amount_std': 0.0,
        
        # 24-Hour Window Defaults
        'txn_count_24h': 0,
        'velocity_acceleration_24h': 0.0,
    }
    
    # If no history exists, return the defaults instantly (Extreme Cold Start)
    if not history:
        return ml_features 
        
    amounts = [float(row.amount) for row in history]
    dates = [row.transaction_date for row in history]
    
    # 3. Calculate Time Gap
    ml_features['minutes_since_last_txn_clean'] = round((txn_time - dates[0]).total_seconds() / 60.0, 2)
    
    # 4. Calculate Z-Score (Requires at least 5 prior txns)
    if len(amounts) > 5:
        hist_avg = sum(amounts) / len(amounts)
        hist_std = np.std(amounts, ddof=1)
        if hist_std > 0:
            ml_features['amount_z_score'] = round((current_amount - hist_avg) / hist_std, 3)
            
    # 5. Calculate Burstiness / Gap Volatility (Requires at least 2 prior txns)
    if len(dates) >= 2:
        # Include current txn time in the recent times list (up to 6 dates for 5 gaps)
        recent_times = [txn_time] + dates[:5]
        gaps = [(recent_times[i] - recent_times[i+1]).total_seconds() / 60.0 for i in range(len(recent_times)-1)]
        if len(gaps) > 1:
            ml_features['gap_volatility_5tx_clean'] = round(float(np.std(gaps, ddof=1)), 2)
            
    # 6. Calculate Merchant Diversity (7-day lookback)
    cutoff_7d = txn_time - timedelta(days=7)
    recent_merchants = {row.merchant_category for row in history if row.transaction_date >= cutoff_7d}
    recent_merchants.add(current_merchant) # Always include the one they are visiting right now
    ml_features['merchant_diversity_7d'] = len(recent_merchants)


    # 7. CALCULATE ROLLING PROFILE WINDOWS (Excluding Current Transaction)
    
    # Define window cutoffs relative to txn_time
    c_7d = txn_time - timedelta(days=7)
    c_30d = txn_time - timedelta(days=30)
    c_90d = txn_time - timedelta(days=90)
    
    # Filter historical amounts strictly for each window
    amounts_7d = [float(row.amount) for row in history if row.transaction_date >= c_7d]
    amounts_30d = [float(row.amount) for row in history if row.transaction_date >= c_30d]
    amounts_90d = [float(row.amount) for row in history if row.transaction_date >= c_90d]
    
    # --- Last 7 Days Calculations ---
    if len(amounts_7d) > 0:
        ml_features['last7days_txn_count'] = len(amounts_7d)
        ml_features['last7days_amount_sum'] = round(sum(amounts_7d), 2)
        ml_features['last7days_amount_avg'] = round(sum(amounts_7d) / len(amounts_7d), 2)
        ml_features['last7days_amount_std'] = round(float(np.std(amounts_7d, ddof=1)), 2) if len(amounts_7d) > 1 else 0.0

    # --- Last 30 Days Calculations ---
    if len(amounts_30d) > 0:
        ml_features['last30days_txn_count'] = len(amounts_30d)
        ml_features['last30days_amount_sum'] = round(sum(amounts_30d), 2)
        ml_features['last30days_amount_avg'] = round(sum(amounts_30d) / len(amounts_30d), 2)
        ml_features['last30days_amount_std'] = round(float(np.std(amounts_30d, ddof=1)), 2) if len(amounts_30d) > 1 else 0.0

    # --- Last 90 Days Calculations ---
    if len(amounts_90d) > 0:
        ml_features['last90days_txn_count'] = len(amounts_90d)
        ml_features['last90days_amount_sum'] = round(sum(amounts_90d), 2)
        ml_features['last90days_amount_avg'] = round(sum(amounts_90d) / len(amounts_90d), 2)
        ml_features['last90days_amount_std'] = round(float(np.std(amounts_90d, ddof=1)), 2) if len(amounts_90d) > 1 else 0.0

    # --- P24H Calculations (24-Hour Velocity & Acceleration) ---
    c_24h = txn_time - timedelta(hours=24)
    amounts_24h = [float(row.amount) for row in history if row.transaction_date >= c_24h]
    
    ml_features['txn_count_24h'] = len(amounts_24h)
    
    if ml_features['last30days_txn_count'] > 0:
        ml_features['velocity_acceleration_24h'] = round(ml_features['txn_count_24h'] / (ml_features['last30days_txn_count'] / 30.0), 2)
    else:
        ml_features['velocity_acceleration_24h'] = 0.0


    # 8. DYNAMIC CUSTOM ARTIFACTS / FEATURES
    # ==========================================
    try:
        from app.models import Artifact
        custom_artifacts = db.query(Artifact).all()
        for art in custom_artifacts:
            cutoff_time = txn_time - timedelta(hours=art.lookback_hours)
            valid_rows = [row for row in history if row.transaction_date >= cutoff_time]
            
            val = 0.0
            agg = art.aggregation.upper()
            art_name = art.name.lower()

            if "distinct_categories" in art_name:
                categories = {row.merchant_category for row in valid_rows if row.merchant_category}
                val = float(len(categories))
            elif "distinct_merchants" in art_name:
                merchants = {row.merchant for row in valid_rows if row.merchant}
                val = float(len(merchants))
            elif "vpn_txn" in art_name:
                val = float(sum(1 for row in valid_rows if bool(row.is_active_vpn)))
            elif "international_txn" in art_name:
                val = float(sum(1 for row in valid_rows if bool(row.is_international)))
            elif "txn_count" in art_name or agg == "COUNT":
                val = float(len(valid_rows))
            else:
                # Amount aggregations
                valid_amounts = [float(row.amount) for row in valid_rows]
                if valid_amounts:
                    if agg == "SUM":
                        val = float(sum(valid_amounts))
                    elif agg == "AVG":
                        val = float(sum(valid_amounts) / len(valid_amounts))
                    elif agg == "MAX":
                        val = float(max(valid_amounts))
                    elif agg == "MIN":
                        val = float(min(valid_amounts))
                    elif agg == "STD":
                        val = float(np.std(valid_amounts, ddof=1)) if len(valid_amounts) > 1 else 0.0
            
            ml_features[art.name] = round(val, 2)
    except Exception as e:
        print(f"Error computing dynamic artifacts: {e}")

    return ml_features