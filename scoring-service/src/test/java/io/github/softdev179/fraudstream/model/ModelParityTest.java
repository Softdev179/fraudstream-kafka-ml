package io.github.softdev179.fraudstream.model;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assertions.assertEquals;

import io.github.softdev179.fraudstream.Golden;
import io.github.softdev179.fraudstream.config.FraudProperties;
import io.github.softdev179.fraudstream.core.FeatureExtractor;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.springframework.core.io.DefaultResourceLoader;

/** ONNX Runtime in Java must give the same probabilities as ONNX Runtime in Python. */
class ModelParityTest {

    static FraudModel load() throws Exception {
        var props = new FraudProperties("classpath:model/fraud_model.onnx", "classpath:model/model_meta.json",
                new FraudProperties.Topics("t", "s", "a"), 1);
        return new FraudModel(props, new DefaultResourceLoader(), Golden.MAPPER);
    }

    @Test
    void javaScoresMatchPythonScores() throws Exception {
        FraudModel model = load();
        List<Golden.Event> golden = Golden.load();
        double[][] rows = golden.stream().map(Golden.Event::features).toArray(double[][]::new);
        double[] scores = model.scoreBatch(rows);
        for (int i = 0; i < scores.length; i++) {
            assertEquals(golden.get(i).score(), scores[i], 1e-6, "event " + golden.get(i).txn().txnId());
        }
        assertEquals(scores[0], model.score(rows[0]), 1e-12);  // single and batch agree
    }

    @Test
    void metadataMatchesFeatureCode() throws Exception {
        ModelMetadata meta = load().metadata();
        assertThat(meta.features()).isEqualTo(FeatureExtractor.FEATURE_NAMES);
        assertThat(meta.blockThreshold()).isGreaterThanOrEqualTo(meta.reviewThreshold());
        assertThat(meta.modelVersion()).isNotBlank();
    }
}
