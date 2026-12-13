package io.github.softdev179.fraudstream.scoring;

import io.github.softdev179.fraudstream.core.Decision;
import io.github.softdev179.fraudstream.core.FeatureExtractor;
import io.github.softdev179.fraudstream.core.ReasonCodes;
import io.github.softdev179.fraudstream.core.Transaction;
import io.github.softdev179.fraudstream.model.FraudModel;
import io.github.softdev179.fraudstream.model.ModelMetadata;
import io.micrometer.core.instrument.Counter;
import io.micrometer.core.instrument.MeterRegistry;
import io.micrometer.core.instrument.Timer;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import org.springframework.stereotype.Service;

/** Transaction in, decision out: features -> model -> thresholds -> reason codes. */
@Service
public class ScoringService {

    private final FeatureExtractor features = new FeatureExtractor();
    private final FraudModel model;
    private final Timer latency;
    private final Map<Decision, Counter> decisions = new EnumMap<>(Decision.class);

    public ScoringService(FraudModel model, MeterRegistry registry) {
        this.model = model;
        this.latency = Timer.builder("fraud.scoring.latency")
                .description("Feature extraction + model inference time")
                .publishPercentiles(0.5, 0.95, 0.99)
                .register(registry);
        for (Decision d : Decision.values()) {
            decisions.put(d, Counter.builder("fraud.decisions").tag("decision", d.name()).register(registry));
        }
        registry.gauge("fraud.tracked.cards", features, FeatureExtractor::trackedCards);
    }

    public ScoreResult score(Transaction t) {
        t.validate();
        long start = System.nanoTime();
        double[] f = features.extract(t);
        double p = model.score(f);
        ModelMetadata meta = model.metadata();
        Decision decision = Decision.of(p, meta.reviewThreshold(), meta.blockThreshold());
        List<String> reasons = decision == Decision.APPROVE ? List.of() : ReasonCodes.of(f);
        long nanos = System.nanoTime() - start;
        latency.record(nanos, java.util.concurrent.TimeUnit.NANOSECONDS);
        decisions.get(decision).increment();
        return new ScoreResult(t.txnId(), t.cardId(), t.amount(), round(p), decision, reasons,
                meta.modelVersion(), System.currentTimeMillis(), nanos / 1_000_000.0);
    }

    public ModelMetadata modelInfo() {
        return model.metadata();
    }

    private static double round(double p) {
        return Math.round(p * 1_000_000d) / 1_000_000d;
    }
}
