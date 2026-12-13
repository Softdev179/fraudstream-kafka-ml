"""Synthetic card-transaction generator with labelled fraud patterns.

Public fraud datasets either need an account to download (Kaggle) or come with
anonymised PCA features (V1..V28) that can't be recomputed from a live event, so
they're useless for building a *streaming* system. This generator produces raw
events with the same fields a payment switch would publish, so the exact same
feature code can run in training (Python) and in production (Java).

Legitimate behaviour
  * every card has a home country (mostly IN), a typical spend level (log-normal),
    1-2 devices, a set of regular merchants and an activity rate
  * some legitimate "unusual" behaviour is injected on purpose so the problem isn't
    trivial: travel abroad, occasional big purchases, a new phone

Fraud patterns (labelled 1)
  * CARD_TESTING     a burst of 2-12 small online payments at new merchants from a new
                     device within minutes, often followed by one large purchase
  * ACCOUNT_TAKEOVER usually a new device (30% hijack a known one), often abroad or
                     at night, amount 1.5-25x the card's normal spend, mostly risky MCCs
  * SUBTLE           a small share of fraud that looks like normal spending, so recall
                     can never be perfect (as in real life)

All randomness comes from one seeded generator, so a given seed always produces the
same dataset.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass

# Merchant category codes (ISO 18245) used by the simulator, with a risk group.
# The SAME table exists in the Java service (MccRisk.java); a test checks they match.
MCC_RISK = {
    "5411": 0,  # grocery
    "5812": 0,  # restaurants
    "5541": 0,  # fuel
    "4111": 0,  # local transport
    "5912": 0,  # pharmacy
    "5311": 1,  # department stores
    "4511": 1,  # airlines
    "7011": 1,  # hotels
    "5732": 2,  # electronics
    "5944": 2,  # jewellery
    "6051": 2,  # quasi-cash / crypto
    "5815": 2,  # digital goods / gift cards
}
NORMAL_MCCS = ["5411", "5812", "5541", "4111", "5912", "5311"]
TRAVEL_MCCS = ["4511", "7011", "5812"]
RISKY_MCCS = ["5732", "5944", "6051", "5815"]
ONLINE_MCCS = ["5815", "5732", "6051"]
FOREIGN = ["AE", "SG", "GB", "US", "TH", "NG", "RU"]

DAY_MS = 86_400_000
HOUR_MS = 3_600_000
MIN_MS = 60_000
START_TS = 1_767_225_600_000  # 2026-01-01T00:00:00Z


@dataclass
class Txn:
    txn_id: str
    card_id: str
    ts: int  # epoch milliseconds
    amount: float  # INR, 2 decimals
    merchant_id: str
    mcc: str
    country: str
    home_country: str
    device_id: str
    channel: str  # POS | ONLINE
    is_fraud: int
    fraud_type: str  # "" for legitimate


class Simulator:
    def __init__(self, n_cards: int, days: int, seed: int):
        self.r = random.Random(seed)
        self.n_cards, self.days = n_cards, days
        self.events: list[Txn] = []
        self._seq = 0

    def _id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}{self._seq:09d}"

    def _emit(self, card, ts, amount, merchant, mcc, country, device, channel, fraud="") -> None:
        self.events.append(Txn(
            txn_id=self._id("T"), card_id=card["id"], ts=int(ts), amount=round(max(amount, 1.0), 2),
            merchant_id=merchant, mcc=mcc, country=country, home_country=card["home"],
            device_id=device, channel=channel, is_fraud=1 if fraud else 0, fraud_type=fraud))

    def _card(self, i: int) -> dict:
        r = self.r
        home = "IN" if r.random() < 0.9 else r.choice(["AE", "SG", "GB"])
        return {
            "id": f"C{i:06d}",
            "home": home,
            "mu": r.uniform(math.log(300), math.log(4000)),  # typical spend, log scale
            "sigma": r.uniform(0.4, 0.9),
            "devices": [f"D{i:06d}a"] + ([f"D{i:06d}b"] if r.random() < 0.3 else []),
            "merchants": [f"M{r.randint(1, 4000):05d}" for _ in range(r.randint(4, 12))],
            "rate_per_day": r.uniform(0.5, 6.0),
        }

    def _legit_day(self, card: dict, day: int) -> None:
        r = self.r
        n = sum(1 for _ in range(12) if r.random() < card["rate_per_day"] / 12)
        traveling = r.random() < 0.03  # legit trip abroad
        country = r.choice(FOREIGN[:5]) if traveling else card["home"]
        for _ in range(n):
            # Daytime-heavy hour distribution; legit night spend exists but is rarer.
            hour = r.choices(range(24), weights=[1, 1, 1, 1, 1, 2, 4, 6, 8, 9, 9, 9, 10, 10,
                                                 9, 9, 9, 10, 10, 9, 8, 6, 4, 2])[0]
            ts = START_TS + day * DAY_MS + hour * HOUR_MS + r.randint(0, HOUR_MS - 1)
            amount = r.lognormvariate(card["mu"], card["sigma"])
            if r.random() < 0.03:  # occasional big legit purchase
                amount *= r.uniform(3, 15)
            mcc = r.choice(TRAVEL_MCCS) if traveling else r.choice(NORMAL_MCCS)
            if r.random() < 0.06:
                mcc = r.choice(RISKY_MCCS)  # legit electronics / jewellery purchase
            merchant = (r.choice(card["merchants"]) if r.random() < 0.8
                        else f"M{r.randint(1, 4000):05d}")
            device = card["devices"][0] if r.random() < 0.85 else card["devices"][-1]
            if r.random() < 0.01:  # new phone, new laptop, a family member's device
                device = self._id("D")
                card["devices"].append(device)
            channel = "ONLINE" if r.random() < 0.3 else "POS"
            self._emit(card, ts, amount, merchant, mcc, country, device, channel)
        if r.random() < 0.03:  # legit burst: metro top-ups, food court, app store
            ts = START_TS + day * DAY_MS + r.randint(9, 21) * HOUR_MS
            for _ in range(r.randint(3, 6)):
                ts += r.randint(20_000, 4 * MIN_MS)
                self._emit(card, ts, r.uniform(20, 400), f"M{r.randint(1, 4000):05d}",
                           r.choice(["4111", "5812", "5815"]), card["home"], card["devices"][0],
                           r.choice(["ONLINE", "POS"]))

    def _card_testing(self, card: dict, day: int) -> None:
        r = self.r
        ts = START_TS + day * DAY_MS + r.randint(0, DAY_MS - HOUR_MS)
        device = self._id("D")
        country = card["home"] if r.random() < 0.5 else r.choice(FOREIGN)
        for _ in range(r.randint(2, 12)):
            ts += r.randint(5_000, 6 * MIN_MS)  # seconds to minutes apart
            self._emit(card, ts, r.uniform(1, 250), f"M{r.randint(4001, 9999):05d}",
                       r.choice(ONLINE_MCCS), country, device, "ONLINE", "CARD_TESTING")
        if r.random() < 0.7:  # the cash-out
            ts += r.randint(60_000, 20 * MIN_MS)
            self._emit(card, ts, math.exp(card["mu"]) * r.uniform(5, 20), f"M{r.randint(4001, 9999):05d}",
                       r.choice(RISKY_MCCS), country, device, "ONLINE", "CARD_TESTING")

    def _takeover(self, card: dict, day: int) -> None:
        r = self.r
        night = r.random() < 0.5
        hour = r.randint(0, 5) if night else r.randint(6, 23)
        ts = START_TS + day * DAY_MS + hour * HOUR_MS + r.randint(0, HOUR_MS - 1)
        # 30% hijack a device the card already uses (remote-access scams), so "new device"
        # alone can't be the answer.
        device = card["devices"][0] if r.random() < 0.3 else self._id("D")
        country = r.choice(FOREIGN) if r.random() < 0.5 else card["home"]
        for _ in range(r.randint(1, 4)):
            ts += r.randint(2 * MIN_MS, 40 * MIN_MS)
            mcc = r.choice(RISKY_MCCS) if r.random() < 0.7 else r.choice(NORMAL_MCCS + TRAVEL_MCCS)
            self._emit(card, ts, math.exp(card["mu"]) * r.uniform(1.5, 25), f"M{r.randint(4001, 9999):05d}",
                       mcc, country, device, r.choice(["ONLINE", "POS"]), "ACCOUNT_TAKEOVER")

    def _subtle(self, card: dict, day: int) -> None:
        r = self.r
        ts = START_TS + day * DAY_MS + r.randint(8, 21) * HOUR_MS + r.randint(0, HOUR_MS - 1)
        for _ in range(r.randint(1, 3)):
            ts += r.randint(10 * MIN_MS, 3 * HOUR_MS)
            self._emit(card, ts, r.lognormvariate(card["mu"], card["sigma"]) * r.uniform(1, 2.5),
                       r.choice(card["merchants"]), r.choice(NORMAL_MCCS + RISKY_MCCS), card["home"],
                       card["devices"][0], "ONLINE", "SUBTLE")

    def run(self) -> list[Txn]:
        r = self.r
        for i in range(self.n_cards):
            card = self._card(i)
            for day in range(self.days):
                self._legit_day(card, day)
            # ~12% of cards are compromised once, after a few days of clean history.
            if r.random() < 0.12:
                attack_day = r.randint(3, self.days - 1)
                kind = r.choices(["ct", "ato", "subtle"], weights=[0.35, 0.4, 0.25])[0]
                {"ct": self._card_testing, "ato": self._takeover, "subtle": self._subtle}[kind](card, attack_day)
        # Kafka delivers per-card events in order; overall we sort by time (ties by id).
        self.events.sort(key=lambda t: (t.ts, t.txn_id))
        return self.events


def generate(n_cards: int = 6000, days: int = 30, seed: int = 42) -> list[Txn]:
    return Simulator(n_cards, days, seed).run()


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic card transactions as JSON lines")
    p.add_argument("--cards", type=int, default=6000)
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/transactions.jsonl")
    a = p.parse_args()
    events = generate(a.cards, a.days, a.seed)
    from pathlib import Path

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for t in events:
            f.write(json.dumps(asdict(t)) + "\n")
    frauds = sum(t.is_fraud for t in events)
    print(f"{len(events)} transactions, {frauds} fraud ({frauds / len(events):.2%}) -> {a.out}")


if __name__ == "__main__":
    main()
