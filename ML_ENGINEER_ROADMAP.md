# Enterprise Real-Time Hybrid Fraud Detection & MLOps Platform
## 🚀 Production ML Engineer Roadmap (16-18 Days)

---

## 🎯 Objective
Transform this Fraud Detection Project from an academic prototype into a production-grade, distributed **Enterprise FinTech Risk Engine** designed to meet the exact technical standards expected of a **Machine Learning Engineer / MLOps Engineer**.

---

## 🏗️ Target System Architecture

```
                                [ Live Payment / Simulator ]
                                             │
                                             ▼
                             [ Apache Kafka: transactions.raw ]
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       ▼                                           ▼
          [ Kafka Consumer / Scoring Worker ]             [ PostgreSQL Sink ]
          - Real-Time Feature Assembly                    - Raw Audit Logs
          - Fast Feature Store Lookup (Profiles)          - Verified Labels
          - Hybrid Scoring (Rules + XGBoost)                       │
          - SHAP Explainability Engine                             │
                       │                                           ▼
                       ▼                           ┌───────────────────────────────┐
          [ Kafka: transactions.scored ]          │     Apache Airflow Engine     │
                       │                           ├───────────────────────────────┤
                       ▼                           │ 1. Daily Profile Aggregator   │
          [ Streamlit Investigator UI ]            │    (p1d, p7d, p14d, p30d, p90d)│
                                                   │ 2. Weekly Model Retraining    │
                                                   └───────────────┬───────────────┘
                                                                   │
                                                                   ▼
                                                       [ MLflow Model Registry ]
                                                       - Hyperparameter Tracking
                                                       - Champion vs Challenger
                                                       - Zero-Downtime Hot-Swap
```

---

## 📅 Phase-by-Phase Roadmap

### 📦 Phase 1: Real-Time Event Streaming with Apache Kafka (Days 1 – 5)
**Goal:** Transition from synchronous HTTP calls to an event-driven architecture capable of ingesting thousands of transactions per second.

* **Day 1: Theory & Container Setup**
  * Understand Kafka Core: Brokers, Topics, Partitions, Offsets, Consumer Groups.
  * Add lightweight Kafka (KRaft mode, no Zookeeper required) to `docker-compose.yml`.
  * Verify broker connectivity on port `9092`.
* **Day 2: Kafka Transaction Producer**
  * Develop `services/kafka_producer.py`.
  * Stream simulated transactional events from dataset/generators into the `transactions.raw` topic.
  * Implement configurable throughput (transactions per second).
* **Day 3: Kafka Scoring Consumer**
  * Develop `services/kafka_consumer.py`.
  * Continuously poll `transactions.raw`, assemble the feature vector, and run the Hybrid Engine (Deterministic Rules + XGBoost model).
* **Day 4: Output Topics & Persistence**
  * Emit enriched events to `transactions.scored` and flagged high-risk events to `transactions.alerts`.
  * Batch insert raw transactions and final scores into PostgreSQL.
* **Day 5: Load Testing & Verification**
  * Test high-concurrency ingestion (burst of 5,000 transactions) to demonstrate zero message loss and graceful consumer backpressure handling.

---

### 🧪 Phase 2: Experiment Tracking & Model Registry with MLflow (Days 6 – 9)
**Goal:** Replace bare `.pkl` file overwrites with enterprise model governance, versioning, and lineage tracking.

* **Day 6: MLflow Setup & Architecture**
  * Understand Runs, Experiments, Artifacts, and the MLflow Model Registry.
  * Add the MLflow Tracking Server into `docker-compose.yml` backed by PostgreSQL artifact metadata storage.
* **Day 7: Instrumenting the XGBoost Training Pipeline**
  * Refactor `app/train_xgboost.py` to log training runs via `mlflow.start_run()`:
    * Parameters: `learning_rate`, `max_depth`, `n_estimators`, `scale_pos_weight`, `subsample`.
    * Metrics: `precision`, `recall`, `f1_score`, `roc_auc`, `pr_auc`.
    * Artifacts: Confusion matrices, Precision-Recall curves, SHAP summary plots.
* **Day 8: Model Registry & Staging Transitions**
  * Programmatically register candidate models under `Fraud_XGBoost_Champion`.
  * Manage model lifecycle stages: `None` $\to$ `Staging` $\to$ `Production`.
* **Day 9: Dynamic Model Hot-Swapping**
  * Configure FastAPI / Scoring Consumer to fetch the active `Production` model artifact directly from the MLflow Model Registry with zero service downtime.

---

### ⚙️ Phase 3: Orchestration & Automated Feature Store with Apache Airflow (Days 10 – 14)
**Goal:** Automate batch customer behavioral profile rollups and continuous model retraining.

* **Day 10: Airflow Setup & DAG Architecture**
  * Understand DAGs, Tasks, Operators, and Schedulers.
  * Add Airflow (Webserver, Scheduler) to `docker-compose.yml`.
* **Day 11: DAG 1 - Daily Customer Profile Aggregation (Feature Store Sync)**
  * Build `dags/daily_customer_profile_aggregation_dag.py`:
    * Runs daily at midnight.
    * Computes rolling behavioral windows: `p1d`, `p7d`, `p14d`, `p30d`, `p90d` transaction counts and volume sums.
    * Updates the `customer_feature_profiles` table in PostgreSQL.
    * Drastically cuts real-time scoring latency from ~200ms to <10ms.
* **Day 12: DAG 2 - Automated Model Retraining & Drift Check**
  * Build `dags/weekly_model_retraining_dag.py`:
    * Step 1: Extract newly labeled transactions since last watermark.
    * Step 2: Validate data quality and check for feature/label drift.
    * Step 3: Trigger MLflow retraining run.
* **Day 13: Champion vs. Challenger Promotion Logic**
  * Evaluate the new Challenger model against the current Champion on holdout validation data.
  * If the Challenger achieves higher Recall without degrading Precision, automatically promote it to `Production` in MLflow and notify the scoring service.
* **Day 14: End-to-End Pipeline Dry Run**
  * Simulate a drift scenario with new evasive fraud patterns, trigger the DAG, and verify automated promotion and hot-swap.

---

### 🖥️ Phase 4: Full Stack Integration, Dashboard Polish & Documentation (Days 15 – 18)
**Goal:** Connect the Streamlit dashboard to all infrastructure services and package the project for ML Engineer interviews.

* **Day 15: Streamlit MLOps Monitoring Dashboard**
  * Add an MLOps & System Health page to Streamlit:
    * Kafka topic consumer lag and streaming throughput metrics.
    * Active MLflow production model version, metrics, and registration date.
    * Status of recent Airflow DAG executions.
* **Day 16: Unified Multi-Container Docker Validation**
  * Run and verify a clean `docker compose up` that orchestrates:
    * `postgres` (Storage & Feature Store)
    * `kafka` (Event Broker)
    * `fastapi` (REST API & Real-time Scorer)
    * `streamlit` (Investigator & MLOps UI)
    * `mlflow` (Model Registry)
    * `airflow-webserver` & `airflow-scheduler` (Orchestration)
* **Day 17: Architectural Whitepaper & Documentation Update**
  * Document the Kappa/Lambda architecture, latency benchmarks, and design choices.
  * Update the project `README.md` with system diagrams, API specs, and setup instructions.
* **Day 18: Resume & Interview Prep**
  * Finalize resume bullet points highlighting Kafka, Airflow, MLflow, and XGBoost.
  * Formulate standard behavioral and system design interview talking points.

---

## 🏆 Key Skills Demonstrated (For ML Engineer Roles)

1. **Distributed Systems & Streaming:** Apache Kafka, Event-driven architecture, Pub/Sub patterns, Backpressure handling.
2. **Feature Engineering & Feature Stores:** Batch rollups, sliding time windows (`p1d` to `p90d`), low-latency inference lookup.
3. **Imbalanced Machine Learning:** Extreme Gradient Boosting (XGBoost), PR-AUC optimization, cost-sensitive learning.
4. **MLOps & Governance:** MLflow tracking & registry, automated model promotion, zero-downtime hot-swapping.
5. **Workflow Orchestration:** Apache Airflow DAG design, scheduling, data drift detection.
6. **Interpretability & Serving:** SHAP (Explainable AI), FastAPI async endpoints, Docker containerization.
