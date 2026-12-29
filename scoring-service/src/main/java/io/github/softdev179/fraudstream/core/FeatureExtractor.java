package io.github.softdev179.fraudstream.core;

import java.util.ArrayDeque;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Java port of ml/fraudml/features.py. The two implementations must produce identical
 * vectors for the same event sequence: FeatureParityTest replays the golden file written
 * by the Python training job through this class and compares every value.
 *
 * <p>State is kept per card in memory. Kafka partitions the topic by card id, so one
 * consumer thread owns a card's events and sees them in order. {@link ConcurrentHashMap#compute}
 * additionally serialises access per card, so REST calls scoring the same card at the same
 * time cannot corrupt its state.
 */
public final class FeatureExtractor {

    public static final List<String> FEATURE_NAMES = List.of(
            "amount", "log_amount", "hour_of_day", "is_night", "is_foreign", "is_online", "mcc_risk",
            "txn_count_5m", "txn_count_1h", "amount_sum_1h", "distinct_merchants_1h", "secs_since_last",
            "amount_to_avg", "is_new_device", "is_new_merchant", "prior_txn_count");

    static final long WINDOW_5M_MS = 5 * 60_000L;
    static final long WINDOW_1H_MS = 60 * 60_000L;
    static final int MAX_KNOWN = 500;

    private record Recent(long ts, double amount, String merchant) {
    }

    private static final class CardState {
        final ArrayDeque<Recent> recent = new ArrayDeque<>();
        long count;
        double amountTotal;
        Long lastTs;
        final LinkedHashSet<String> devices = new LinkedHashSet<>();
        final LinkedHashSet<String> merchants = new LinkedHashSet<>();
    }

    private final ConcurrentHashMap<String, CardState> state = new ConcurrentHashMap<>();
    private final int maxCards;

    /** Unbounded: one state per card, as in training. */
    public FeatureExtractor() {
        this(0);
    }

    /**
     * @param maxCards cap on tracked cards (0 = unbounded). When a new card arrives at the cap an
     *                 arbitrary card's history is dropped. That keeps a public demo instance from
     *                 running out of memory; a production service would keep this state in a store
     *                 with TTLs (Redis, or a Kafka Streams state store) instead.
     */
    public FeatureExtractor(int maxCards) {
        this.maxCards = maxCards;
    }

    /** Computes the feature vector for {@code t}, then records {@code t} in the card's history. */
    public double[] extract(Transaction t) {
        if (maxCards > 0 && state.size() >= maxCards && !state.containsKey(t.cardId())) {
            var it = state.keySet().iterator();
            if (it.hasNext()) {
                state.remove(it.next());
            }
        }
        double[][] out = new double[1][];
        state.compute(t.cardId(), (card, s) -> {
            CardState st = (s == null) ? new CardState() : s;
            out[0] = computeThenUpdate(st, t);
            return st;
        });
        return out[0];
    }

    public int trackedCards() {
        return state.size();
    }

    private static double[] computeThenUpdate(CardState s, Transaction t) {
        long ts = t.ts();
        double amount = t.amount();

        while (!s.recent.isEmpty() && ts - s.recent.peekFirst().ts() > WINDOW_1H_MS) {
            s.recent.pollFirst();
        }

        int count5m = 0;
        int count1h = 0;
        double sum1h = 0.0;
        Set<String> merchants1h = new HashSet<>();
        for (Recent e : s.recent) {           // same iteration order as Python, so sums match exactly
            long age = ts - e.ts();
            if (age <= WINDOW_1H_MS) {
                count1h++;
                sum1h += e.amount();
                merchants1h.add(e.merchant());
                if (age <= WINDOW_5M_MS) {
                    count5m++;
                }
            }
        }

        long hour = Math.floorMod(Math.floorDiv(ts, 3_600_000L), 24L);
        double secsSinceLast = (s.lastTs == null) ? -1.0 : Math.max(0.0, (ts - s.lastTs) / 1000.0);
        double amountToAvg = (s.count == 0) ? 1.0 : amount / (s.amountTotal / s.count);

        double[] f = {
                amount,
                Math.log1p(amount),
                hour,
                hour <= 5 ? 1.0 : 0.0,
                t.country().equals(t.homeCountry()) ? 0.0 : 1.0,
                "ONLINE".equals(t.channel()) ? 1.0 : 0.0,
                MccRisk.of(t.mcc()),
                count5m,
                count1h,
                sum1h,
                merchants1h.size(),
                secsSinceLast,
                amountToAvg,
                s.devices.contains(t.deviceId()) ? 0.0 : 1.0,
                s.merchants.contains(t.merchantId()) ? 0.0 : 1.0,
                s.count,
        };

        // Update AFTER computing: an event never sees itself.
        s.recent.addLast(new Recent(ts, amount, t.merchantId()));
        s.count++;
        s.amountTotal += amount;
        s.lastTs = (s.lastTs == null) ? ts : Math.max(s.lastTs, ts);
        remember(s.devices, t.deviceId());
        remember(s.merchants, t.merchantId());
        return f;
    }

    /** Insertion-ordered set capped at MAX_KNOWN; the oldest entry is evicted first (same as Python). */
    private static void remember(LinkedHashSet<String> known, String key) {
        if (known.add(key) && known.size() > MAX_KNOWN) {
            known.remove(known.iterator().next());
        }
    }
}
