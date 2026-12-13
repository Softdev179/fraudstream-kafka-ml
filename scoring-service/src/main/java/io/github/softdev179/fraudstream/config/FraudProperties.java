package io.github.softdev179.fraudstream.config;

import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Settings under {@code fraud.*} in application.yml, overridable with env vars such as
 * FRAUD_TOPICS_TRANSACTIONS or FRAUD_MODEL_PATH.
 *
 * @param modelPath  Spring resource location of the ONNX model
 * @param metaPath   model metadata written by the training job (feature order, thresholds, version)
 * @param topics     Kafka topic names
 * @param partitions partitions to create for each topic when it doesn't exist
 */
@ConfigurationProperties(prefix = "fraud")
public record FraudProperties(String modelPath, String metaPath, Topics topics, int partitions) {

    public record Topics(String transactions, String scores, String alerts) {
    }
}
