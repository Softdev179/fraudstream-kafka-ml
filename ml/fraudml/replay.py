"""Replay simulated transactions into Kafka so the scoring service has live traffic.

Each event is published to the ``transactions`` topic with the CARD ID AS THE KEY.
Kafka sends every message with the same key to the same partition, and a partition is
consumed by one consumer at a time, in order. So all events of one card reach the same
scoring-service instance in order, which is what its in-memory per-card feature state
needs. Using a random key would scatter a card's events across instances and break
the velocity features.

Usage:
    pip install -e ".[kafka]"
    python -m fraudml.replay --bootstrap localhost:9092 --rate 50 --limit 5000
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

from fraudml.simulate import generate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--topic", default="transactions")
    ap.add_argument("--rate", type=float, default=50.0, help="events per second (0 = as fast as possible)")
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--cards", type=int, default=500)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    from confluent_kafka import Producer  # optional dependency

    producer = Producer({"bootstrap.servers": a.bootstrap, "acks": "all", "linger.ms": 5,
                         "enable.idempotence": True})
    failures = []

    def on_delivery(err, msg):
        if err is not None:
            failures.append(str(err))

    events = generate(a.cards, a.days, a.seed)[: a.limit]
    frauds = 0
    for i, t in enumerate(events, 1):
        payload = asdict(t)
        frauds += payload.pop("is_fraud")
        payload.pop("fraud_type")  # labels are never sent to the scoring service
        producer.produce(a.topic, key=t.card_id, value=json.dumps(payload), on_delivery=on_delivery)
        producer.poll(0)
        if a.rate > 0:
            time.sleep(1.0 / a.rate)
        if i % 500 == 0:
            print(f"sent {i} events ({frauds} labelled fraud so far)")
    producer.flush(30)
    print(f"done: {len(events)} events, {frauds} fraud, {len(failures)} delivery failures")


if __name__ == "__main__":
    main()
