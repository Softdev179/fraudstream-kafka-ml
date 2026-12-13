package io.github.softdev179.fraudstream.core;

import java.util.Map;

/** Merchant category risk groups. MUST match MCC_RISK in ml/fraudml/simulate.py (checked by a test). */
public final class MccRisk {

    public static final Map<String, Integer> TABLE = Map.ofEntries(
            Map.entry("5411", 0), Map.entry("5812", 0), Map.entry("5541", 0), Map.entry("4111", 0),
            Map.entry("5912", 0), Map.entry("5311", 1), Map.entry("4511", 1), Map.entry("7011", 1),
            Map.entry("5732", 2), Map.entry("5944", 2), Map.entry("6051", 2), Map.entry("5815", 2));

    /** Unknown codes are treated as medium risk, as in training. */
    public static int of(String mcc) {
        return TABLE.getOrDefault(mcc, 1);
    }

    private MccRisk() {
    }
}
