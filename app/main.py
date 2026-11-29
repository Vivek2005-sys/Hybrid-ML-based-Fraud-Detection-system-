import json
import os
import asyncio
from app.utils.imap_listener import start_email_poller
import joblib
import pandas as pd
from datetime import datetime, date, timedelta
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager
import logging
import traceback
import pandas as pd
from datetime import datetime, timedelta
from fastapi import Depends
from sqlalchemy.orm import Session
from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session
from pydantic import BaseModel
from json_logic import jsonLogic
import shap
from . import models, database
from rules import rule_engine

# Automatically creates tables in PostgreSQL if they do not exist
models.Base.metadata.create_all(bind=database.engine)

# --- ML CHAMPION MODEL & FEATURE CONFIGURATION ---
# Default fallback features
DEFAULT_FEATURE_COLS = [
    'amount', 'is_active_vpn', 'is_international',
    'minutes_since_last_txn_clean', 'gap_volatility_5tx_clean', 'amount_z_score', 'merchant_diversity_7d',
    'hour_of_day', 'is_night_txn', 'is_high_risk_category',
    'p7d_txn_count', 'p7d_avg_amount', 'p7d_sum_amount', 'p7d_std_amount',
    'p30d_txn_count', 'p30d_avg_amount', 'p30d_sum_amount', 'p30d_std_amount',
    'p90d_txn_count', 'p90d_avg_amount'
]

DECISION_THRESHOLD = 0.30
ml_artifacts: Dict[str, Any] = {}


def load_ml_artifacts():
    model_path = "ml_features/champion_model.pkl"
    meta_path = "ml_features/model_metadata.json"
    
    if not os.path.exists(model_path):
        model_path = "./ml_features/champion_model.pkl"
        meta_path = "./ml_features/model_metadata.json"
        
    # Load Dynamic Features
    try:
        with open(meta_path, 'r') as f:
            meta = json.load(f)
            ml_artifacts["feature_cols"] = meta.get("feature_cols", DEFAULT_FEATURE_COLS)
            print(f"✅ Model metadata loaded. Features: {len(ml_artifacts['feature_cols'])}")
    except Exception as e:
        print(f"⚠️ Could not load model_metadata.json, falling back to defaults. {e}")
        ml_artifacts["feature_cols"] = DEFAULT_FEATURE_COLS

    # Load Champion Model
    try:
        ml_artifacts["champion_model"] = joblib.load(model_path)
        print("✅ Champion XGBoost model loaded into RAM successfully.")
        
        # Initialize SHAP explainer
        ml_artifacts["explainer"] = shap.TreeExplainer(ml_artifacts["champion_model"])
        print("✅ SHAP TreeExplainer initialized successfully.")
    except Exception as e:
        print(f"❌ Warning: Could not load champion_model.pkl or initialize SHAP: {e}")
        ml_artifacts["champion_model"] = None
        ml_artifacts["explainer"] = None

# --- FASTAPI LIFESPAN (Load Model Once on Startup) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_ml_artifacts()
    
    # Start the background email poller
    asyncio.create_task(start_email_poller())
    print("Application Startup Complete - Models Loaded and Email Poller Started")

    yield
    ml_artifacts.clear()

app = FastAPI(title="Fraud Detection API", lifespan=lifespan)

@app.get("/model_metadata")
def get_model_metadata():
    """Returns the currently loaded ML model metadata for the UI."""
    meta_path = "ml_features/model_metadata.json"
    if not os.path.exists(meta_path):
        meta_path = "./ml_features/model_metadata.json"
        
    try:
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                return {"status": "success", "data": json.load(f)}
    except Exception as e:
        logger.error(f"Failed to read metadata: {e}")
        
    # Return default fallback if not found
    return {"status": "success", "data": None}

@app.post("/reload_model")
def reload_model():
    """Hot-swaps the XGBoost model in RAM dynamically."""
    load_ml_artifacts()
    return {"status": "success", "message": "Model and features reloaded dynamically."}

@app.post("/compute_features")
def compute_features():
    """Triggers the separate Feature / Profiles Computation Pipeline and writes to 'features' table."""
    try:
        from app.compute_features import compute_and_save_features
        summary = compute_and_save_features()
        return {"status": "success", "message": "Features and profiles computed and saved to 'features' table.", "summary": summary}
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/retrain_model")
def retrain_model():
    """Triggers the XGBoost retraining pipeline locally inside the API container."""
    try:
        from app.train_xgboost import train_champion_model
        metadata = train_champion_model()
        # Automatically reload into memory
        load_ml_artifacts()
        return {"status": "success", "message": "Model retrained and hot-swapped successfully.", "metadata": metadata}
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

# --- LOAD RULES DYNAMICALLY ---
print("Loading JSON Logic Rules from rules.json...")
try:
    with open('./rules/rules.json', 'r') as f:
        rules_data = json.load(f)
    LEGACY_RULES = rules_data.get('rules', [])
    print(f"Successfully loaded {len(LEGACY_RULES)} rules.")
except Exception as e:
    print(f"Warning: Could not load rules.json: {e}")
    LEGACY_RULES = []

# Dependency to safely open and close the database session
def get_db():
    db = database.SessionLocal()
    try:
        yield db
    finally:
        db.close()


# --- Pydantic Schemas (Input Data Shapes) ---

class CustomerRequest(BaseModel):
    first_name: str
    last_name: str
    email: str
    phone_number: str
    date_of_birth: date
    city: str
    state: str

class TransactionRequest(BaseModel):
    customer_id: int
    amount: float
    txn_type: str
    merchant : str
    merchant_category: str
    is_active_vpn: Optional[bool] = False
    is_international: Optional[bool] = False
    transaction_date: Optional[datetime] = None

class RuleTrigger(BaseModel):
    rule_id: str
    rule_name: str
    score_impact: float
    description: str

class ScoreResponse(BaseModel):
    customer_id: int
    amount: float
    final_score: float
    results: Dict[str, Any]

# --- Endpoints ---

@app.get("/")
def read_root():
    return {"status": "System Online"}


# --- CUSTOMER ENDPOINTS ---

@app.post("/customers")
def create_customer(cust: CustomerRequest, db: Session = Depends(get_db)):
    db_cust = models.Customer(
        first_name=cust.first_name,
        last_name=cust.last_name,
        email=cust.email,
        phone_number=cust.phone_number,
        date_of_birth=cust.date_of_birth,
        city=cust.city,
        state=cust.state
    )
    db.add(db_cust)
    db.commit()
    db.refresh(db_cust)
    return {
        "status": "success",
        "customer_id": db_cust.id,
        "first_name": db_cust.first_name,
        "last_name": db_cust.last_name,
        "city": db_cust.city,
        "state": db_cust.state
    }


@app.get("/customers")
def get_all_customers(db: Session = Depends(get_db)):
    customers = db.query(models.Customer).all()
    return {
        "status": "success",
        "total_results": len(customers),
        "data": customers
    }


@app.delete("/customers/{customer_id}")
def delete_customer(customer_id: int, db: Session = Depends(get_db)):
    cust = db.query(models.Customer).filter(models.Customer.id == customer_id).first()

    if not cust:
        raise HTTPException(status_code=404, detail="Customer not found")

    db.delete(cust)
    db.commit()

    return {
        "status": "success",
        "message": f"Customer {customer_id} permanently deleted."
    }


# --- TRANSACTION ENDPOINTS ---

@app.post("/transactions")
def create_transaction(txn: TransactionRequest, db: Session = Depends(get_db)):
    txn_time = txn.transaction_date or datetime.utcnow()

    db_txn = models.Transaction(
        customer_id=txn.customer_id,
        amount=txn.amount,
        merchant=txn.merchant,
        txn_type=txn.txn_type,
        merchant_category=txn.merchant_category,
        is_active_vpn=txn.is_active_vpn,
        is_international=txn.is_international,
        transaction_date=txn_time,
        is_fraud=0
    )
    db.add(db_txn)
    db.commit()
    db.refresh(db_txn)

    return {
        "status": "success",
        "transaction_id": db_txn.id,
        "customer_id": db_txn.customer_id,
        "amount": db_txn.amount,
        "merchant": db_txn.merchant
    }


@app.get("/transactions")
def get_all_transactions(db: Session = Depends(get_db)):
    transactions = db.query(models.Transaction).all()
    return {
        "status": "success",
        "total_results": len(transactions),
        "data": transactions
    }


@app.get("/transactions/{transaction_id}")
def get_transaction(transaction_id: str, db: Session = Depends(get_db)):
    txn = db.query(models.Transaction).filter(models.Transaction.id == transaction_id).first()

    if not txn:
        raise HTTPException(status_code=404, detail="Transaction not found")

    return {"status": "success", "data": txn}




logger = logging.getLogger("uvicorn.error")

@app.post("/score", response_model=ScoreResponse)
def score_transaction(txn: TransactionRequest, db: Session = Depends(get_db)):
    txn_time = txn.transaction_date or (datetime.utcnow() + timedelta(hours=5, minutes=30))
    txn_time = txn_time.replace(tzinfo=None)

    # 1. Evaluate Rule Engine & Retrieve Computed Feature Snapshot
    total_score, max_rule_score, risk_level, current_velocity, triggered_rules, observations = rule_engine.evaluate_transaction(db, txn, txn_time)

    # 2. Evaluate ML Champion Model using the returned 'observations' snapshot
    ml_model = ml_artifacts.get("champion_model")
    ml_score = 0.0
    ml_explanation = []
    ml_narrative = "Explainability skipped."

    if ml_model is not None and isinstance(observations, dict):
        try:
            # Flatten features from transaction and ml_snapshot
            flat_features = {
                'amount': txn.amount,
                'is_active_vpn': int(txn.is_active_vpn) if txn.is_active_vpn else 0,
                'is_international': int(txn.is_international) if txn.is_international else 0
            }
            
            ml_snapshot = observations.get("ml_features", {})
            flat_features.update(ml_snapshot)
            
            df_input = pd.DataFrame([flat_features])

            # [ADDITION 1] Convert booleans to integers (XGBoost requirement)
            for col in df_input.columns:
                if df_input[col].dtype == 'bool':
                    df_input[col] = df_input[col].astype(int)

            # [ADDITION 2] Ensure missing expected columns exist and log mismatches
            current_feature_cols = ml_artifacts.get("feature_cols", [])
            missing_cols = [c for c in current_feature_cols if c not in df_input.columns]
            if missing_cols:
                logger.warning(f"⚠️ Features missing from observations (defaulted to 0.0): {missing_cols}")
                for col in missing_cols:
                    df_input[col] = 0.0

            # Select exact feature set in strict training column order
            X_input = df_input[current_feature_cols].astype(float)

            # [ADDITION 3] Predict probability
            probs = ml_model.predict_proba(X_input)
            ml_score = float(probs[0][1])
            logger.info(f"✅ Calculated ML Fraud Score: {ml_score:.4f}")

            # [ADDITION 4] Compute SHAP Explainability
            explainer = ml_artifacts.get("explainer")
            if explainer:
                try:
                    from ml_features.shap_explainer import generate_explanation
                    ml_explanation, ml_narrative = generate_explanation(explainer, X_input, current_feature_cols, ml_score, DECISION_THRESHOLD)
                except Exception as e:
                    logger.error(f"⚠️ SHAP Explanation Failed: {e}")
                    logger.error(traceback.format_exc())

        except Exception as e:
            logger.error(f"❌ ML Prediction Failed: {str(e)}")
            logger.error(traceback.format_exc())
            ml_score = 0.0
            ml_explanation = [{"error": "SHAP explanation failed"}]
            ml_narrative = "Explainability engine encountered an error."
    else:
        logger.warning(f"⚠️ Skipping ML Scoring: Model loaded={ml_model is not None}, Dict snapshot={isinstance(observations, dict)}")

    # 3. Compute Max Risk & Final Decision Action via Corroborated Hybrid Arbitration
    normalized_rule_score = min(max_rule_score / 100.0, 1.0) if max_rule_score > 1.0 else max_rule_score

    # Distinguish deterministic hard rules from soft contextual rules (e.g. Late Night, Night Owl VPN)
    # Hard rules: velocity amount >= 50k, international high limit, or high risk category with high velocity
    HARD_RULES = {"Velocity_Amount", "International_High_Limit", "High_Value_Risky_Category"}
    has_hard_rule = any(r.get("name") in HARD_RULES for r in triggered_rules)

    if has_hard_rule or max_rule_score >= 80:
        # Hard rules strictly override and block
        unified_score = round(max(normalized_rule_score, ml_score), 4)
    elif normalized_rule_score >= DECISION_THRESHOLD and ml_score >= 0.15:
        # Soft rule corroborated by ML behavioral suspicion
        unified_score = round(max(normalized_rule_score, ml_score), 4)
    else:
        # Soft rule without ML confirmation: ML overrides to protect genuine customers from false alarms
        unified_score = round(ml_score, 4)

    if max_rule_score >= 100 or unified_score >= 0.70 or (has_hard_rule and unified_score >= 0.50):
        final_action = "BLOCK"
        final_risk_level = "HIGH"
    elif unified_score >= DECISION_THRESHOLD:
        final_action = "REVIEW"
        final_risk_level = "MEDIUM"
    else:
        final_action = "ALLOW"
        final_risk_level = "LOW"

    # 4. Save Test Data to Database
    results = {
        "max_rule_score": max_rule_score,
        "ml_fraud_score": round(ml_score, 4),
        "ml_explanation": ml_explanation,
        "ml_narrative": ml_narrative,
        "risk_level": final_risk_level,
        "final_action": final_action,
        "triggered_rules": triggered_rules
    }

    new_test_score = models.TransactionScore(
        customer_id=txn.customer_id,
        amount=txn.amount,
        merchant=txn.merchant,
        txn_type=txn.txn_type,
        merchant_category=txn.merchant_category,
        transaction_date=txn_time,
        is_active_vpn=txn.is_active_vpn,
        is_international=txn.is_international,
        observations=observations,
        results=results,
        velocity_30m_count=current_velocity,
        final_score=unified_score
    )
    db.add(new_test_score)
    db.commit()

    # 5. Return Unified Hybrid Response
    return ScoreResponse(
        customer_id=txn.customer_id,
        amount=txn.amount,
        final_score=unified_score,
        results=results
    )