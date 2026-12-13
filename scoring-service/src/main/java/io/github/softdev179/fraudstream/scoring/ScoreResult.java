package io.github.softdev179.fraudstream.scoring;

import io.github.softdev179.fraudstream.core.Decision;
import java.util.List;

/** Published to the scores topic for every transaction, and to the alerts topic when not APPROVE. */
public record ScoreResult(
        String txnId,
        String cardId,
        double amount,
        double score,
        Decision decision,
        List<String> reasons,
        String modelVersion,
        long scoredAtMs,
        double latencyMs) {
}
