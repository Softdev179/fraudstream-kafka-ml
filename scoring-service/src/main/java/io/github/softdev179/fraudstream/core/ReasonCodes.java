package io.github.softdev179.fraudstream.core;

import java.util.ArrayList;
import java.util.List;

/**
 * Human-readable reasons attached to REVIEW and BLOCK decisions, so an analyst (or a
 * customer-service agent) sees WHY a transaction was flagged without reading a model.
 *
 * <p>These are rule-based reason codes derived from the same feature vector, the approach
 * card schemes have long used. They explain which risk signals are present; they are not
 * the model's exact attribution. Exact per-feature attribution (SHAP) is computed offline
 * in Python for model validation.
 */
public final class ReasonCodes {

    public static List<String> of(double[] f) {
        List<String> reasons = new ArrayList<>();
        if (f[7] >= 3) reasons.add("VELOCITY_5M: " + (int) f[7] + " transactions in the last 5 minutes");
        else if (f[8] >= 6) reasons.add("VELOCITY_1H: " + (int) f[8] + " transactions in the last hour");
        if (f[15] > 0 && f[12] >= 4) reasons.add(String.format("AMOUNT_SPIKE: %.1fx the card's average", f[12]));
        if (f[13] == 1 && f[15] > 0) reasons.add("NEW_DEVICE: device never seen on this card");
        if (f[4] == 1) reasons.add("FOREIGN: transaction outside the card's home country");
        if (f[6] == 2) reasons.add("HIGH_RISK_MCC: electronics, jewellery, quasi-cash or digital goods");
        if (f[3] == 1) reasons.add("NIGHT: between 00:00 and 05:59 UTC");
        if (f[10] >= 4) reasons.add("MANY_MERCHANTS_1H: " + (int) f[10] + " different merchants in an hour");
        if (reasons.isEmpty()) reasons.add("MODEL_PATTERN: combination of signals, no single rule fired");
        return reasons;
    }

    private ReasonCodes() {
    }
}
