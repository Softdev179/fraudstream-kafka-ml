# FraudStream: real-time card fraud detection on Kafka

[![CI](https://github.com/Softdev179/fraudstream-kafka-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Softdev179/fraudstream-kafka-ml/actions/workflows/ci.yml)

Every card transaction is scored for fraud **as it streams through Kafka**, in under a
millisecond, by a gradient-boosted model running **inside a Spring Boot service**. Each
decision (approve / review / block) comes with human-readable reasons.

The hard part of real-time ML isn't the model. It's making sure the features the model
sees in production are computed **exactly** the way they were in training. This project
proves that with a parity test: the Python training features and the Java serving features
are compared value by value on 5,220 events, and they match exactly.

```mermaid
flowchart LR
  subgraph Offline["Offline (Python)"]
    S[Simulator<br/>labelled transactions] --> F1[features.py<br/>streaming features]
    F1 --> T[XGBoost training<br/>time-based split]
    T --> E[Evaluate + pick thresholds<br/>on validation]
    E --> O[(fraud_model.onnx<br/>model_meta.json<br/>golden_features.json)]
  end
  subgraph Online["Online (Java, Spring Boot)"]
    K1[[Kafka: transactions<br/>key = card_id]] --> L[Listener]
    L --> F2[FeatureExtractor.java<br/>per-card state]
    F2 --> M[ONNX Runtime]
    M --> D[Decision + reason codes]
    D --> K2[[fraud-scores]]
    D -- REVIEW / BLOCK --> K3[[fraud-alerts]]
    L -- poison message --> K4[[transactions.DLT]]
    R[REST /api/score] --> F2
  end
  O -. model + metadata .-> M
  O -. parity tests .-> F2
```

## Results (test period: days 25-29, never seen in training or threshold selection)

| Metric | Model | Rules baseline |
|---|---|---|
| PR-AUC | **0.843** | n/a |
| ROC-AUC | 0.993 | n/a |
| Review queue: precision / recall | 47.8% / **85.0%** | 30.9% / 50.5% |
| Auto-block: precision / recall | **93.4%** / 73.9% | n/a |
| Fraud amount caught | **89.4%** of ₹34.6 lakh | n/a |
| Net saving after review cost (₹150 per alert) | ₹29.7 lakh | n/a |

102,415 test transactions, 459 fraudulent (0.45%). Full numbers in
[`docs/model_metrics.json`](docs/model_metrics.json).

**Reading these honestly**
- The data is **synthetic** (see below), so absolute numbers are not comparable to a real
  bank's. What carries over is the method: time-based split, cost-based thresholds,
  comparison against a rules baseline, and parity testing.
- PR-AUC is reported, not accuracy: with 0.45% fraud, predicting "legit" for everything is
  99.55% accurate and catches nothing.
- The block threshold was chosen for 95% precision on validation data. On the later test
  period it delivered 93.4%: thresholds drift, which is why production systems recalibrate.

## Why synthetic data?

Public fraud datasets either need an account to download, or ship anonymised PCA features
(`V1`...`V28`) that can't be recomputed from a live event, which makes them useless for a
streaming system. [`ml/fraudml/simulate.py`](ml/fraudml/simulate.py) generates raw events
with the fields a payment switch publishes, plus three labelled fraud patterns (card
testing, account takeover, subtle fraud) and legitimate behaviour that deliberately looks
suspicious (travel, big purchases, new phones, bursts of small payments). It's seeded, so
results are reproducible.

## Repository layout

```
ml/                          Python: simulate, features, train, evaluate, export
  fraudml/simulate.py        synthetic transactions with labelled fraud patterns
  fraudml/features.py        16 streaming features (the single source of truth)
  fraudml/train.py           XGBoost, time split, thresholds, ONNX export, golden file
  fraudml/replay.py          publishes simulated traffic to Kafka, keyed by card
  tests/
scoring-service/             Java 21 + Spring Boot 3.5
  core/                      plain Java: Transaction, FeatureExtractor, MccRisk, Decision, ReasonCodes
  model/FraudModel.java      ONNX Runtime inference + model metadata checks
  scoring/ScoringService     features -> model -> decision, Micrometer metrics
  kafka/                     listener, topics, retry + dead-letter handling
  web/ScoringController      POST /api/score, GET /api/model
  src/test/                  feature parity, model parity, embedded-Kafka integration
docker-compose.yml           Kafka (KRaft) + scoring service + Kafka UI
```

## Run it

**1. Train the model** (Python 3.10+; about 20 seconds)
```bash
cd ml
pip install -e ".[dev,kafka]"
pytest -q
python -m fraudml.train --out artifacts --publish   # --publish copies the model into the Java service
```

**2. Test the Java service** (JDK 21, Maven)
```bash
cd scoring-service
mvn verify          # parity tests + full Kafka integration test on an embedded broker
```

**3. Run everything with Docker**
```bash
docker compose up --build -d                         # Kafka, scoring service, Kafka UI
cd ml && python -m fraudml.replay --rate 100 --limit 5000
```
- Kafka UI at http://localhost:8081: watch `fraud-scores` and `fraud-alerts` fill up.
- Metrics at http://localhost:8080/actuator/prometheus (`fraud_scoring_latency`, `fraud_decisions_total`).
- Score one transaction synchronously:
```bash
curl -X POST localhost:8080/api/score -H 'content-type: application/json' -d '{
  "txn_id":"T1","card_id":"C9","ts":1767225600000,"amount":499.0,"merchant_id":"M1",
  "mcc":"5411","country":"IN","home_country":"IN","device_id":"D1","channel":"POS"}'
```

## Design decisions

| Decision | Why |
|---|---|
| **Kafka key = card id** | All of a card's events go to one partition, so one consumer sees them in order, which per-card velocity features need. |
| **Features computed only from past events** | Prevents leakage: the training features are exactly what the service can know at decision time. |
| **Golden-file parity tests** | Python writes features and scores for 5,220 events; Java must reproduce both (features to 1e-9, scores to 1e-6). |
| **XGBoost → ONNX → Java** | In-process inference in well under a millisecond, no Python model server to run. |
| **Time-based train / validation / test split** | A random split leaks a card's future into training and inflates scores. |
| **Two thresholds from validation data** | Review threshold minimises missed-fraud amount + review cost; block threshold targets 95% precision. |
| **Rule-based reason codes** | Analysts need a reason with every alert; exact model attribution (SHAP) is done offline. |
| **Retry, then dead-letter topic** | A malformed message can't block a partition; it's kept for inspection instead. |
| **Startup check of feature names** | The service refuses to start if the model expects different features. |

## Limitations and next steps

- Per-card state lives in the service's memory: it's lost on restart and isn't shared across
  instances during a rebalance. Production: Kafka Streams state stores (changelog-backed) or Redis.
- No state expiry for cards that go quiet; a TTL-based eviction is needed at scale.
- At-least-once processing: a crash can re-score some events; consumers de-duplicate by `txn_id`.
- Reason codes are rules, not model attributions.
- No feedback loop yet: confirmed fraud and chargebacks should flow back as labels for retraining,
  with drift monitoring on score distributions.

## License

MIT
