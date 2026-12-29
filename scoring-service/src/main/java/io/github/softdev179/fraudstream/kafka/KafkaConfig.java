package io.github.softdev179.fraudstream.kafka;

import io.github.softdev179.fraudstream.config.FraudProperties;
import org.apache.kafka.clients.admin.NewTopic;
import org.apache.kafka.common.TopicPartition;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.kafka.config.TopicBuilder;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.listener.CommonErrorHandler;
import org.springframework.kafka.listener.DeadLetterPublishingRecoverer;
import org.springframework.kafka.listener.DefaultErrorHandler;
import org.springframework.util.backoff.FixedBackOff;

@Configuration
@ConditionalOnProperty(name = "fraud.kafka.enabled", havingValue = "true", matchIfMissing = true)
public class KafkaConfig {

    /** Topics are created at startup if missing (KafkaAdmin does this for NewTopic beans). */
    @Bean
    NewTopic transactionsTopic(FraudProperties p) {
        return TopicBuilder.name(p.topics().transactions()).partitions(p.partitions()).replicas(1).build();
    }

    @Bean
    NewTopic scoresTopic(FraudProperties p) {
        return TopicBuilder.name(p.topics().scores()).partitions(p.partitions()).replicas(1).build();
    }

    @Bean
    NewTopic alertsTopic(FraudProperties p) {
        return TopicBuilder.name(p.topics().alerts()).partitions(p.partitions()).replicas(1).build();
    }

    @Bean
    NewTopic deadLetterTopic(FraudProperties p) {
        return TopicBuilder.name(p.topics().transactions() + ".DLT").partitions(1).replicas(1).build();
    }

    /**
     * A message that fails (bad JSON, missing fields) is retried twice, one second apart,
     * then copied to "transactions.DLT" and skipped. Without this, one poison message
     * would be retried forever and block every card on that partition.
     * Validation errors are not retried at all: retrying can't fix a malformed event.
     */
    @Bean
    CommonErrorHandler errorHandler(KafkaTemplate<String, String> template, FraudProperties p) {
        var recoverer = new DeadLetterPublishingRecoverer(template,
                (rec, ex) -> new TopicPartition(p.topics().transactions() + ".DLT", 0));
        var handler = new DefaultErrorHandler(recoverer, new FixedBackOff(1000L, 2));
        handler.addNotRetryableExceptions(IllegalArgumentException.class,
                com.fasterxml.jackson.core.JsonProcessingException.class);
        return handler;
    }
}
