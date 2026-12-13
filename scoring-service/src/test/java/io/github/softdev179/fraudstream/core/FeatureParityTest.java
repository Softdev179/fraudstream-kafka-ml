package io.github.softdev179.fraudstream.core;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assertions.assertEquals;

import io.github.softdev179.fraudstream.Golden;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;

/**
 * Training/serving parity: the Java feature code must reproduce the Python training
 * features exactly. If someone changes a window, a default or the feature order on one
 * side only, this test fails before the model ever sees a wrong vector.
 */
class FeatureParityTest {

    @Test
    void javaFeaturesMatchPythonForEveryGoldenEvent() throws Exception {
        List<Golden.Event> golden = Golden.load();
        assertThat(golden).hasSizeGreaterThan(1000);
        FeatureExtractor fx = new FeatureExtractor();
        for (Golden.Event e : golden) {
            double[] java = fx.extract(e.txn());
            assertEquals(e.features().length, java.length);
            for (int i = 0; i < java.length; i++) {
                double tol = 1e-9 * Math.max(1.0, Math.abs(e.features()[i]));
                assertEquals(e.features()[i], java[i], tol,
                        () -> "txn " + e.txn().txnId() + " feature " + FeatureExtractor.FEATURE_NAMES);
            }
        }
    }

    @Test
    void mccTableMatchesPython() throws Exception {
        Path py = Path.of("..", "ml", "fraudml", "simulate.py");
        if (!Files.exists(py)) return;  // service built outside the monorepo
        String src = Files.readString(py);
        String block = src.substring(src.indexOf("MCC_RISK = {"), src.indexOf("}", src.indexOf("MCC_RISK = {")));
        Matcher m = Pattern.compile("\"(\\d{4})\":\\s*(\\d)").matcher(block);
        Map<String, Integer> python = new HashMap<>();
        while (m.find()) python.put(m.group(1), Integer.parseInt(m.group(2)));
        assertThat(python).isEqualTo(MccRisk.TABLE);
    }

    @Test
    void eventNeverSeesItselfAndWindowsEvict() {
        FeatureExtractor fx = new FeatureExtractor();
        long t0 = 1_767_225_600_000L;
        double[] first = fx.extract(txn("a", t0, "M1"));
        assertEquals(0, first[7]);   // txn_count_5m
        assertEquals(-1, first[11]); // secs_since_last
        fx.extract(txn("b", t0 + 60_000, "M2"));
        double[] third = fx.extract(txn("c", t0 + 61 * 60_000, "M3"));
        assertEquals(1, third[8]);   // t0 is 61 min old (evicted); t0+1min is exactly 60 min old (inclusive)
        assertEquals(2, third[15]);  // prior_txn_count counts all history
    }

    @Test
    void decisionThresholds() {
        assertEquals(Decision.APPROVE, Decision.of(0.1, 0.6, 0.95));
        assertEquals(Decision.REVIEW, Decision.of(0.6, 0.6, 0.95));
        assertEquals(Decision.BLOCK, Decision.of(0.99, 0.6, 0.95));
    }

    @Test
    void reasonCodesNameTheSignals() {
        double[] f = new double[16];
        f[7] = 5; f[12] = 8; f[13] = 1; f[15] = 20; f[4] = 1; f[6] = 2;
        assertThat(ReasonCodes.of(f)).anyMatch(r -> r.startsWith("VELOCITY_5M"))
                .anyMatch(r -> r.startsWith("AMOUNT_SPIKE")).anyMatch(r -> r.startsWith("NEW_DEVICE"))
                .anyMatch(r -> r.startsWith("FOREIGN")).anyMatch(r -> r.startsWith("HIGH_RISK_MCC"));
        assertThat(ReasonCodes.of(new double[16])).containsExactly(
                "MODEL_PATTERN: combination of signals, no single rule fired");
    }

    private static Transaction txn(String id, long ts, String merchant) {
        return new Transaction(id, "C1", ts, 100.0, merchant, "5411", "IN", "IN", "D1", "POS");
    }
}
