package io.github.softdev179.fraudstream.core;

import static org.assertj.core.api.Assertions.assertThat;

import org.junit.jupiter.api.Test;

class FeatureExtractorCapTest {

    static Transaction txn(String card, long ts) {
        return new Transaction("t-" + card + ts, card, ts, 100.0, "m", "5411", "IN", "IN", "d", "POS");
    }

    @Test
    void trackedCardsNeverExceedTheCap() {
        FeatureExtractor fx = new FeatureExtractor(3);
        for (int i = 0; i < 10; i++) {
            fx.extract(txn("card-" + i, 1_000_000L + i));
        }
        assertThat(fx.trackedCards()).isEqualTo(3);
    }

    @Test
    void knownCardKeepsItsHistoryAtTheCap() {
        FeatureExtractor fx = new FeatureExtractor(2);
        fx.extract(txn("a", 1_000_000L));
        fx.extract(txn("b", 1_000_001L));
        fx.extract(txn("a", 1_000_002L));   // existing card: nothing is evicted
        assertThat(fx.trackedCards()).isEqualTo(2);
    }

    @Test
    void zeroMeansUnbounded() {
        FeatureExtractor fx = new FeatureExtractor();
        for (int i = 0; i < 50; i++) {
            fx.extract(txn("card-" + i, 1_000_000L + i));
        }
        assertThat(fx.trackedCards()).isEqualTo(50);
    }
}
