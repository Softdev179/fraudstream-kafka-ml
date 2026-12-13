package io.github.softdev179.fraudstream.core;

/**
 * A card transaction as published by the payment switch to the {@code transactions} topic.
 * JSON uses snake_case (card_id, home_country, ...); Spring's Jackson is configured with the
 * SNAKE_CASE naming strategy, so these camelCase components map automatically.
 */
public record Transaction(
        String txnId,
        String cardId,
        long ts,
        double amount,
        String merchantId,
        String mcc,
        String country,
        String homeCountry,
        String deviceId,
        String channel) {

    /** Fail fast on events the feature code cannot handle, instead of scoring garbage. */
    public void validate() {
        if (txnId == null || txnId.isBlank()) throw new IllegalArgumentException("txn_id is required");
        if (cardId == null || cardId.isBlank()) throw new IllegalArgumentException("card_id is required");
        if (ts <= 0) throw new IllegalArgumentException("ts must be epoch milliseconds");
        if (!(amount > 0) || Double.isInfinite(amount)) throw new IllegalArgumentException("amount must be > 0");
        if (merchantId == null || deviceId == null || country == null || homeCountry == null || channel == null) {
            throw new IllegalArgumentException("merchant_id, device_id, country, home_country and channel are required");
        }
    }
}
