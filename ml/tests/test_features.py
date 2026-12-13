import math

import pytest

from fraudml.features import FEATURE_NAMES, FeatureExtractor
from fraudml.simulate import MCC_RISK, generate

MIN = 60_000


def txn(ts, amount=100.0, card="C1", merchant="M1", device="D1", country="IN", mcc="5411", channel="POS"):
    return {"card_id": card, "ts": ts, "amount": amount, "merchant_id": merchant, "mcc": mcc,
            "country": country, "home_country": "IN", "device_id": device, "channel": channel}


def feat(vec, name):
    return vec[FEATURE_NAMES.index(name)]


def test_first_transaction_has_no_history():
    f = FeatureExtractor().extract(txn(0, 250.0))
    assert len(f) == len(FEATURE_NAMES) == 16
    assert feat(f, "txn_count_1h") == 0 and feat(f, "prior_txn_count") == 0
    assert feat(f, "secs_since_last") == -1.0 and feat(f, "amount_to_avg") == 1.0
    assert feat(f, "is_new_device") == 1.0 and feat(f, "log_amount") == pytest.approx(math.log1p(250.0))


def test_current_event_never_counts_itself():
    fx = FeatureExtractor()
    fx.extract(txn(0))
    f = fx.extract(txn(MIN))
    assert feat(f, "txn_count_5m") == 1  # only the earlier one


def test_windows_and_eviction():
    fx = FeatureExtractor()
    for i in range(3):
        fx.extract(txn(i * MIN, 10.0, merchant=f"M{i}"))   # t = 0, 1, 2 min
    f = fx.extract(txn(4 * MIN))
    assert feat(f, "txn_count_5m") == 3 and feat(f, "amount_sum_1h") == 30.0
    assert feat(f, "distinct_merchants_1h") == 3
    f = fx.extract(txn(62 * MIN))  # t=0 and t=1min now older than one hour
    assert feat(f, "txn_count_1h") == 2  # events at 2 and 4 minutes
    assert feat(f, "txn_count_5m") == 0


def test_window_boundary_is_inclusive():
    fx = FeatureExtractor()
    fx.extract(txn(0))
    assert feat(fx.extract(txn(5 * MIN)), "txn_count_5m") == 1  # exactly 5 minutes old counts


def test_amount_to_avg_and_novelty():
    fx = FeatureExtractor()
    fx.extract(txn(0, 100.0))
    fx.extract(txn(MIN, 300.0))
    f = fx.extract(txn(2 * MIN, 1000.0, device="D2", merchant="M9", country="AE", mcc="5944"))
    assert feat(f, "amount_to_avg") == pytest.approx(1000.0 / 200.0)
    assert feat(f, "is_new_device") == 1 and feat(f, "is_new_merchant") == 1
    assert feat(f, "is_foreign") == 1 and feat(f, "mcc_risk") == 2
    assert feat(f, "secs_since_last") == 60.0


def test_cards_are_independent():
    fx = FeatureExtractor()
    fx.extract(txn(0, card="A"))
    assert feat(fx.extract(txn(MIN, card="B")), "prior_txn_count") == 0


def test_unknown_mcc_is_medium_risk_and_night_flag():
    f = FeatureExtractor().extract(txn(3 * 3_600_000, mcc="9999"))
    assert feat(f, "mcc_risk") == 1 and feat(f, "hour_of_day") == 3 and feat(f, "is_night") == 1


def test_simulation_is_deterministic_and_labelled():
    a, b = generate(80, 10, seed=3), generate(80, 10, seed=3)
    assert [t.txn_id for t in a] == [t.txn_id for t in b]
    assert all(x.ts <= y.ts for x, y in zip(a, a[1:]))
    assert {t.fraud_type for t in a if t.is_fraud} <= {"CARD_TESTING", "ACCOUNT_TAKEOVER", "SUBTLE"}
    assert all(t.mcc in MCC_RISK for t in a)
