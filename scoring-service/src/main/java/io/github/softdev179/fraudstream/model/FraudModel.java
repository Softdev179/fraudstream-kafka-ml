package io.github.softdev179.fraudstream.model;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.github.softdev179.fraudstream.config.FraudProperties;
import io.github.softdev179.fraudstream.core.FeatureExtractor;
import jakarta.annotation.PreDestroy;
import java.io.IOException;
import java.io.InputStream;
import java.util.Map;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.core.io.ResourceLoader;
import org.springframework.stereotype.Component;

/**
 * Runs the XGBoost model exported to ONNX, in-process, with ONNX Runtime.
 *
 * <p>Why ONNX instead of calling a Python model server over HTTP: no network hop (scoring
 * takes well under a millisecond), one less service to deploy and scale, and the model is a
 * versioned file shipped with the service. OrtSession is thread-safe for run(), so one
 * session is shared by all Kafka consumer and HTTP threads.
 */
@Component
public class FraudModel {

    private static final Logger log = LoggerFactory.getLogger(FraudModel.class);

    private final OrtEnvironment env;
    private final OrtSession session;
    private final ModelMetadata meta;

    public FraudModel(FraudProperties props, ResourceLoader resources, ObjectMapper mapper)
            throws IOException, OrtException {
        try (InputStream in = resources.getResource(props.metaPath()).getInputStream()) {
            this.meta = mapper.readValue(in, ModelMetadata.class);
        }
        // Refuse to start if the model expects different features than this code computes:
        // a silent mismatch would score every transaction wrongly.
        if (!FeatureExtractor.FEATURE_NAMES.equals(meta.features())) {
            throw new IllegalStateException("Model features " + meta.features()
                    + " do not match FeatureExtractor " + FeatureExtractor.FEATURE_NAMES);
        }
        byte[] bytes;
        try (InputStream in = resources.getResource(props.modelPath()).getInputStream()) {
            bytes = in.readAllBytes();
        }
        this.env = OrtEnvironment.getEnvironment();
        this.session = env.createSession(bytes, new OrtSession.SessionOptions());
        log.info("Loaded fraud model {} ({} features, review >= {}, block >= {})", meta.modelVersion(),
                meta.features().size(), meta.reviewThreshold(), meta.blockThreshold());
    }

    /** Fraud probability (0..1) for one feature vector. */
    public double score(double[] features) {
        return scoreBatch(new double[][] {features})[0];
    }

    /** Scores many vectors in one ONNX call; much faster per event than one call each. */
    public double[] scoreBatch(double[][] rows) {
        float[][] input = new float[rows.length][];
        for (int i = 0; i < rows.length; i++) {
            input[i] = new float[rows[i].length];
            for (int j = 0; j < rows[i].length; j++) {
                input[i][j] = (float) rows[i][j];  // the model was trained and exported on float32
            }
        }
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, input);
             OrtSession.Result result = session.run(Map.of(meta.inputName(), tensor))) {
            OnnxValue probs = result.get("probabilities")
                    .orElseThrow(() -> new IllegalStateException("model has no 'probabilities' output"));
            float[][] p = (float[][]) probs.getValue();  // [n, 2]: P(legit), P(fraud)
            double[] out = new double[p.length];
            for (int i = 0; i < p.length; i++) {
                out[i] = p[i][1];
            }
            return out;
        } catch (OrtException e) {
            throw new IllegalStateException("ONNX inference failed", e);
        }
    }

    public ModelMetadata metadata() {
        return meta;
    }

    @PreDestroy
    void close() throws OrtException {
        session.close();
    }
}
