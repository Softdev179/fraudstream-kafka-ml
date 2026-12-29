package io.github.softdev179.fraudstream.kafka;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.github.softdev179.fraudstream.config.FraudProperties;
import io.github.softdev179.fraudstream.core.Decision;
import io.github.softdev179.fraudstream.core.Transaction;
import io.github.softdev179.fraudstream.scoring.ScoreResult;
import io.github.softdev179.fraudstream.scoring.ScoringService;
import org.apache.kafka.clients.consumer.ConsumerRecord;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

/**
 * Consumes transactions, scores them and publishes the result.
 *
 * <p>Messages are keyed by card id, so a card's events always land on the same partition and
 * are processed in order by one consumer thread, which the per-card feature state relies on.
 * Results are keyed by card id too, so downstream consumers get the same ordering.
 *
 * <p>Delivery is at-least-once: offsets are committed after the listener returns, so after a
 * crash some events are scored again. Duplicates are identified downstream by txn_id.
 */
@Component
@ConditionalOnProperty(name = "fraud.kafka.enabled", havingValue = "true", matchIfMissing = true)
public class TransactionListener {

    private static final Logger log = LoggerFactory.getLogger(TransactionListener.class);

    private final ScoringService scoring;
    private final KafkaTemplate<String, String> kafka;
    private final ObjectMapper mapper;
    private final FraudProperties props;

    public TransactionListener(ScoringService scoring, KafkaTemplate<String, String> kafka,
                               ObjectMapper mapper, FraudProperties props) {
        this.scoring = scoring;
        this.kafka = kafka;
        this.mapper = mapper;
        this.props = props;
    }

    @KafkaListener(topics = "${fraud.topics.transactions}", groupId = "${spring.kafka.consumer.group-id}",
            concurrency = "${fraud.consumer-concurrency:3}")
    public void onTransaction(ConsumerRecord<String, String> record) throws JsonProcessingException {
        Transaction t = mapper.readValue(record.value(), Transaction.class);
        ScoreResult result = scoring.score(t);
        String json = mapper.writeValueAsString(result);
        kafka.send(props.topics().scores(), t.cardId(), json);
        if (result.decision() != Decision.APPROVE) {
            kafka.send(props.topics().alerts(), t.cardId(), json);
            log.info("{} txn={} card={} score={} reasons={}", result.decision(), t.txnId(), t.cardId(),
                    result.score(), result.reasons());
        }
    }
}
