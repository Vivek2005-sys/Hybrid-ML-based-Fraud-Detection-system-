# FraudShield AI: Enterprise Real-Time Fraud Prevention & Explainable AI

[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Apache Airflow](https://img.shields.io/badge/Apache%20Airflow-2.8+-017CEE?style=flat&logo=apacheairflow&logoColor=white)](https://airflow.apache.org)
[![Apache Kafka](https://img.shields.io/badge/Kafka%20%2F%20Redpanda-Streaming-ED1C24?style=flat&logo=apachekafka&logoColor=white)](https://redpanda.com)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-4169E1?style=flat&logo=postgresql&logoColor=white)](https://www.postgresql.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-Champion%20Model-18534F?style=flat)](https://xgboost.readthedocs.io)

An enterprise-grade, high-throughput fraud prevention system that bridges the gap between deterministic regulatory rules and behavioural machine learning through **Corroborated Dual-Signal Arbitration**.

Evaluated across **1.53M transactions** (and 306,518 out-of-time test transactions), FraudShield AI slashes false alarms from naive rule fusions by **99.96%** while maintaining **96.94% recall** and **98.34% precision**.

---

## 🏛️ System Architecture

```
                       ┌─────────────────────────────────────────┐
                       │   Ingestion (HTTP REST / Kafka Topic)   │
                       └────────────────────┬────────────────────┘
                                            │
                     ┌──────────────────────┴──────────────────────┐
                     ▼                                             ▼
          ┌─────────────────────┐                       ┌─────────────────────┐
          │  Rule Engine (JSON) │                       │  XGBoost ML Engine  │
          │  - Velocity checks  │                       │  - 22 rolling feats │
          │  - Hard compliance  │                       │  - Behavioral drift │
          └──────────┬──────────┘                       └──────────┬──────────┘
                     │                                             │
                     └──────────────────────┬──────────────────────┘
                                            ▼
                         ┌─────────────────────────────────────┐
                         │  Corroborated Dual-Signal Arbitrator │
                         │  - Hard Rules: Reject immediately   │
                         │  - Soft Rules: Require ML >= 0.15   │
                         └──────────────────┬──────────────────┘
                                            │
                        ┌───────────────────┴───────────────────┐
                        ▼                                       ▼
             ┌─────────────────────┐                 ┌─────────────────────┐
             │   Streamlit Web UI  │                 │ PostgreSQL & Airflow│
             │   Case Mgmt / SHAP  │                 │ Continuous Learning │
             └─────────────────────┘                 └─────────────────────┘
```

---

## ⚡ Key Highlights & Innovations

1. **Corroborated Dual-Signal Arbitration**:
   * Traditional naive rule-fusions (`max(rule, ml)`) spike false positives because static heuristics (e.g. late-night shopping) trigger on thousands of innocent users.
   * FraudShield divides rules into **Hard Rules** (high velocity spikes, international AML limits) and **Soft Rules** (contextual warnings). Soft rules only escalate when corroborated by ML ($\text{score} \ge 0.15$), cutting false alarms from 65,619 down to 22.

2. **Sub-Millisecond Inference & SHAP Explainability**:
   * Sub-10ms end-to-end evaluation latency.
   * Integrated TreeSHAP waterfall feature contributions returned directly to fraud analysts.

3. **Continuous Retraining with Zero-Downtime Hot Swapping**:
   * Apache Airflow pipeline computes rolling profile features at 11:30 PM and runs continuous Champion XGBoost retraining at midnight.
   * Atomic in-memory model hot-swap (`/reload_model`) without dropping open customer connections.

4. **Event-Driven Streaming Architecture**:
   * Full support for Kafka / Redpanda streaming producers and consumers for microsecond batching.

5. **Multi-Page Analyst Command Center**:
   * **Live Feed**: Real-time traffic radar, velocity surges, risk distributions.
   * **Customer History**: 7d / 14d / 30d / 90d spending profile analysis.
   * **Case Management**: Workflow queue to approve, reject, or request OTP/email verification.
   * **Rule Configurator**: Live no-code threshold tweaking without redeployment.
   * **Model Management**: Drift observability, feature importance curves, and confusion matrix reports.

---

## 📊 Benchmark & Evaluation Results (306,518 Test Transactions)

| Architecture / Model | Precision | Recall | False Positives |
|---|---|---|---|
| Rule Engine Only (Legacy) | 1.84% | 23.36% | 65,617 |
| Naive Fusion (`max(rule, ml)`) | 1.95% | 99.85% | 65,619 |
| XGBoost Standalone | 99.85% | 94.66% | **2** |
| **FraudShield AI (Corroborated Hybrid)** | **98.34%** | **96.94%** | **22** |

---

## 🛠️ Tech Stack

* **API & Scoring**: FastAPI, Uvicorn (ASGI), Pydantic
* **Machine Learning**: XGBoost, Scikit-Learn, SHAP, NumPy, Pandas
* **Database & Feature Store**: PostgreSQL 15, SQLAlchemy, Psycopg2
* **Data Streaming**: Apache Kafka / Redpanda, `kafka-python`
* **Pipelines & Orchestration**: Apache Airflow 2.8+ (LocalExecutor)
* **Frontend**: Streamlit multi-page dashboard, Plotly, Altair
* **Containerization**: Docker & Docker Compose

---

## 🚀 Quickstart & Setup

### Prerequisites
* [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
* At least 6GB RAM allocated to Docker.

### 1. Clone & Launch Stack
```bash
git clone https://github.com/Vivek2005-sys/Hybrid-ML-based-Fraud-Detection-system-.git
cd Hybrid-ML-based-Fraud-Detection-system-

# Start all containers in background
docker compose up -d
```

### 2. Verify Services
| Service | URL | Default Port |
|---|---|---|
| **Investigator UI** | [http://localhost:8501](http://localhost:8501) | `8501` |
| **FastAPI Swagger Docs** | [http://localhost:8000/docs](http://localhost:8000/docs) | `8000` |
| **Airflow Webserver** | [http://localhost:8080](http://localhost:8080) | `8080` (airflow / airflow) |
| **PostgreSQL Database** | `localhost:5433` (db name: `fraud_db`) | `5433` |

---

## 📬 API Usage & Payload Specifications

### 1. Scoring a Transaction (`POST /score`)
```json
POST http://localhost:8000/score
Content-Type: application/json

{
  "customer_id": 6012,
  "amount": 75000.0,
  "txn_type": "UPI",
  "merchant": "Luxury Jewelers",
  "merchant_category": "Luxury Goods",
  "is_active_vpn": true,
  "is_international": false,
  "transaction_date": "2026-11-29T02:30:00"
}
```

#### Sample Response:
```json
{
  "customer_id": 6012,
  "amount": 75000.0,
  "final_score": 0.88,
  "results": {
    "action": "BLOCK",
    "risk_level": "CRITICAL",
    "rule_score": 0.85,
    "ml_score": 0.89,
    "triggered_rules": [
      {
        "rule_id": "High_Value_Risky_Category",
        "rule_name": "High Value in High Risk Category",
        "score_impact": 0.85
      }
    ],
    "shap_contributions": {
      "amount": "+0.32",
      "is_active_vpn": "+0.18",
      "last7days_amount_sum": "+0.24"
    }
  }
}
```

### 2. Testing with Postman
A pre-built, updated Postman collection is included in the root directory:
* Import `Fraud Detection API.postman_collection.json` into Postman.
* Contains sample requests for **Health Checks**, **Customer CRUD**, **Transaction Scoring**, **Feature Precomputation**, and **Model Reloading**.

---

## 📂 Repository Structure

```text
├── app/                  # FastAPI scoring service, DB connector, and models
│   ├── main.py           # Core endpoints & corroborated dual-signal arbitrator
│   ├── compute_features.py # Feature store rolling window calculation
│   ├── train_xgboost.py  # Model continuous retraining pipeline
│   ├── database.py       # SQLAlchemy engine & pool management
│   └── models.py         # DB schema definitions
├── dags/                 # Apache Airflow scheduled workflows
│   ├── features_computation_dag.py # 11:30 PM profile precomputation
│   └── fraud_retraining_dag.py     # 12:00 AM continuous XGBoost retraining
├── services/             # Kafka / Redpanda streaming components
│   ├── kafka_producer.py # High-volume transaction stream generator
│   ├── kafka_consumer.py # Real-time event scoring pipeline
│   ├── create_topics.py  # Topic provisioning
│   └── run_benchmark.py  # Performance benchmarking script
├── rules/                # Deterministic JSON Logic rules
│   ├── rules.json        # Rule definitions & score impacts
│   └── rule_engine.py    # Sub-millisecond evaluation engine
├── ml_features/          # Champion model artifacts & metadata
│   ├── champion_model.pkl# Pre-trained production model
│   └── model_metadata.json# 22-feature production schema
├── UI/                   # Streamlit Multi-Page Analyst Workbench
│   ├── main.py           # System status & KPI overview
│   └── pages/            # Live Feed, History, Cases, Rules, Artifacts, Models
├── eval.py               # 306k test transaction evaluation script
├── docker-compose.yml    # Full stack container orchestration
└── Dockerfile            # Production FastAPI container specification
```

---

## 📜 License
This project is licensed under the MIT License. Developed for research and enterprise fraud prevention.