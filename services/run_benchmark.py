"""
Benchmark Benchmark Runner for Kafka Ingestion & Real-Time Scoring.
Streams the 10,000 transactions through Kafka and measures throughput,
latency, and final risk distribution (ALLOW, REVIEW, BLOCK).
"""
import sys
import os
import time
import json
import pandas as pd
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.kafka_producer import TransactionProducer
from services.kafka_consumer import ScoringConsumer

SAMPLE_CSV = os.path.join("ml_features", "sample data", "sample-10k-trxn.csv")

def run_benchmark(batch_size=500):
    print("=" * 70)
    print(f"[START] KAFKA END-TO-END PIPELINE BENCHMARK (Batch: {batch_size} transactions)")
    print("=" * 70)

    # 1. Producer streams transactions into Kafka
    producer = TransactionProducer()
    print(f"\n[PRODUCER] Reading {batch_size} transactions from {SAMPLE_CSV}...")
    df = pd.read_csv(SAMPLE_CSV, nrows=batch_size)
    records = df.to_dict(orient="records")

    start_prod = time.time()
    for txn in records:
        if "transaction_date" not in txn or pd.isna(txn["transaction_date"]):
            txn["transaction_date"] = datetime.now().isoformat()
        producer.send_transaction(txn)
    producer.producer.flush()
    prod_time = time.time() - start_prod
    producer.close()

    prod_tps = batch_size / prod_time if prod_time > 0 else 0
    print(f"[PRODUCER] [SUCCESS] Ingested {batch_size} transactions in {prod_time:.2f}s ({prod_tps:.0f} txns/sec)")

    # 2. Consumer reads from Kafka and executes Rule + ML Scoring
    print("\n[CONSUMER] Starting ML & Rule scoring consumer...")
    consumer = ScoringConsumer()
    
    # We will score all incoming transactions until timeout or batch reached
    start_consume = time.time()
    
    # Track metrics
    stats = {"ALLOW": 0, "REVIEW": 0, "BLOCK": 0}
    latencies = []
    
    db = consumer.consumer
    # Process
    processed = 0
    db_session = consumer.score_single_transaction.__globals__["SessionLocal"]()
    
    try:
        for message in consumer.consumer:
            t0 = time.time()
            res = consumer.score_single_transaction(message.value, db_session)
            t_score = (time.time() - t0) * 1000  # ms
            latencies.append(t_score)
            
            action = res["final_action"]
            stats[action] = stats.get(action, 0) + 1
            processed += 1

            if processed % 100 == 0 or processed == batch_size:
                avg_lat = sum(latencies[-100:]) / len(latencies[-100:])
                print(f"  [Scored: {processed:04d}/{batch_size}] | Current Batch Latency: {avg_lat:.2f}ms/txn | Stats: {stats}")

            if processed >= batch_size:
                break
    finally:
        db_session.close()
        consumer.close()

    total_consume_time = time.time() - start_consume
    avg_latency = sum(latencies) / len(latencies) if latencies else 0
    score_tps = processed / total_consume_time if total_consume_time > 0 else 0

    print("\n" + "=" * 70)
    print("[SUMMARY] BENCHMARK RESULTS SUMMARY")
    print("=" * 70)
    print(f"* Total Processed Transactions : {processed}")
    print(f"* Ingestion Speed (Kafka)      : {prod_tps:.0f} transactions/sec")
    print(f"* Full ML+Rule Scoring Speed   : {score_tps:.0f} transactions/sec")
    print(f"* Average End-to-End Latency   : {avg_latency:.2f} ms per transaction")
    print(f"* Risk Decision Breakdown:")
    print(f"    - ALLOW  (Low Risk)        : {stats['ALLOW']} ({stats['ALLOW']/processed*100:.1f}%)")
    print(f"    - REVIEW (Suspicious)      : {stats['REVIEW']} ({stats['REVIEW']/processed*100:.1f}%)")
    print(f"    - BLOCK  (Confirmed Fraud) : {stats['BLOCK']} ({stats['BLOCK']/processed*100:.1f}%)")
    print("=" * 70)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=500, help="Number of transactions to run")
    args = parser.parse_args()

    run_benchmark(batch_size=args.batch)
