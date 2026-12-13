package io.github.softdev179.fraudstream.model;

import java.util.List;
import java.util.Map;

/** Contents of model_meta.json, written by ml/fraudml/train.py next to the ONNX file. */
public record ModelMetadata(
        String modelVersion,
        List<String> features,
        Map<String, Double> thresholds,
        String inputName,
        Integer trainedOnDays,
        Integer seed) {

    public double reviewThreshold() {
        return thresholds.get("review");
    }

    public double blockThreshold() {
        return thresholds.get("block");
    }
}
