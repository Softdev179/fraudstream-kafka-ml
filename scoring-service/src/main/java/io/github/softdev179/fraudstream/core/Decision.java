package io.github.softdev179.fraudstream.core;

/** What the payment switch should do with the transaction. */
public enum Decision {
    /** Score below the review threshold. */
    APPROVE,
    /** Send to an analyst queue (and possibly step-up authentication such as an OTP). */
    REVIEW,
    /** Score above the block threshold, where precision was at least 95% on validation data. */
    BLOCK;

    public static Decision of(double score, double reviewThreshold, double blockThreshold) {
        if (score >= blockThreshold) return BLOCK;
        if (score >= reviewThreshold) return REVIEW;
        return APPROVE;
    }
}
