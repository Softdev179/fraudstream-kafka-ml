"""Streaming feature extraction: the single source of truth for what the model sees.

Every feature is computed ONLY from the current event and the card's *earlier* events,
exactly as a streaming service sees them. That is the whole point: if training
features used information from the future (e.g. "number of transactions this hour"
counted over the full hour), the model would look great offline and fail in
production. This is called training/serving skew, or label leakage.

The Java service implements the same algorithm in FeatureExtractor.java, and a
parity test replays a golden file produced here through the Java code and checks
every feature matches to 1e-9. Change one side without the other and CI fails.

Feature vector (order matters: it is the model's input order)
  0 amount              transaction amount (INR)
  1 log_amount          ln(1 + amount): tames the long tail
  2 hour_of_day         0-23, from the event timestamp in UTC
  3 is_night            1 if hour_of_day <= 5
  4 is_foreign          1 if country != card's home country
  5 is_online           1 if channel == ONLINE
  6 mcc_risk            0 low, 1 medium, 2 high (see simulate.MCC_RISK), 1 if unknown
  7 txn_count_5m        card's earlier transactions in the last 5 minutes
  8 txn_count_1h        ... in the last hour
  9 amount_sum_1h       sum of their amounts in the last hour
 10 distinct_merchants_1h
 11 secs_since_last     seconds since the card's previous transaction, -1 if none
 12 amount_to_avg       amount / mean of all earlier amounts, 1.0 if no history
 13 is_new_device       1 if this device was never seen on this card before
 14 is_new_merchant     1 if this merchant was never seen on this card before
 15 prior_txn_count     total earlier transactions on the card
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from fraudml.simulate import MCC_RISK

FEATURE_NAMES = [
    "amount", "log_amount", "hour_of_day", "is_night", "is_foreign", "is_online", "mcc_risk",
    "txn_count_5m", "txn_count_1h", "amount_sum_1h", "distinct_merchants_1h", "secs_since_last",
    "amount_to_avg", "is_new_device", "is_new_merchant", "prior_txn_count",
]
WINDOW_5M_MS = 5 * 60_000
WINDOW_1H_MS = 60 * 60_000
MAX_KNOWN = 500  # cap per-card device/merchant memory so state can't grow without bound


@dataclass
class CardState:
    recent: deque = field(default_factory=deque)  # (ts, amount, merchant) within the last hour
    count: int = 0
    amount_total: float = 0.0
    last_ts: int | None = None
    devices: dict = field(default_factory=dict)  # insertion-ordered set, oldest evicted first
    merchants: dict = field(default_factory=dict)


def _remember(known: dict, key: str) -> None:
    if key in known:
        return
    known[key] = None
    if len(known) > MAX_KNOWN:
        del known[next(iter(known))]


class FeatureExtractor:
    """Stateful, per-card. Call ``extract`` once per event, in event order per card."""

    def __init__(self) -> None:
        self.state: dict[str, CardState] = {}

    def extract(self, t: dict) -> list[float]:
        s = self.state.setdefault(t["card_id"], CardState())
        ts, amount = int(t["ts"]), float(t["amount"])

        # Evict events older than one hour. Events are per-card ordered; a late event
        # (ts earlier than the newest seen) simply evicts nothing.
        while s.recent and ts - s.recent[0][0] > WINDOW_1H_MS:
            s.recent.popleft()

        count_5m = count_1h = 0
        sum_1h = 0.0
        merchants_1h = set()
        for ets, eamount, emerchant in s.recent:
            age = ts - ets
            if age <= WINDOW_1H_MS:
                count_1h += 1
                sum_1h += eamount
                merchants_1h.add(emerchant)
                if age <= WINDOW_5M_MS:
                    count_5m += 1

        hour = (ts // 3_600_000) % 24
        secs_since_last = -1.0 if s.last_ts is None else max(0.0, (ts - s.last_ts) / 1000.0)
        amount_to_avg = 1.0 if s.count == 0 else amount / (s.amount_total / s.count)

        features = [
            amount,
            math.log1p(amount),
            float(hour),
            1.0 if hour <= 5 else 0.0,
            1.0 if t["country"] != t["home_country"] else 0.0,
            1.0 if t["channel"] == "ONLINE" else 0.0,
            float(MCC_RISK.get(t["mcc"], 1)),
            float(count_5m),
            float(count_1h),
            sum_1h,
            float(len(merchants_1h)),
            secs_since_last,
            amount_to_avg,
            0.0 if t["device_id"] in s.devices else 1.0,
            0.0 if t["merchant_id"] in s.merchants else 1.0,
            float(s.count),
        ]

        # Update state AFTER computing features: the current event never sees itself.
        s.recent.append((ts, amount, t["merchant_id"]))
        s.count += 1
        s.amount_total += amount
        s.last_ts = ts if s.last_ts is None else max(s.last_ts, ts)
        _remember(s.devices, t["device_id"])
        _remember(s.merchants, t["merchant_id"])
        return features
