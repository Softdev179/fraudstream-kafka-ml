package io.github.softdev179.fraudstream;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.github.softdev179.fraudstream.core.Transaction;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import org.apache.kafka.clients.consumer.Consumer;
import org.apache.kafka.clients.consumer.ConsumerRecord;
import org.apache.kafka.common.serialization.StringDeserializer;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.MediaType;
import org.springframework.kafka.core.DefaultKafkaConsumerFactory;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.test.EmbeddedKafkaBroker;
import org.springframework.kafka.test.context.EmbeddedKafka;
import org.springframework.kafka.test.utils.KafkaTestUtils;
import org.springframework.test.web.servlet.MockMvc;

/**
 * Whole service against a real (embedded) Kafka broker: transactions in, scores and alerts
 * out, poison messages to the dead-letter topic, plus the REST endpoints.
 */
@SpringBootTest(properties = "spring.kafka.bootstrap-servers=${spring.embedded.kafka.brokers}")
@EmbeddedKafka(partitions = 1)
@AutoConfigureMockMvc
class ScoringIntegrationTest {

    @Autowired KafkaTemplate<String, String> kafka;
    @Autowired EmbeddedKafkaBroker broker;
    @Autowired ObjectMapper mapper;
    @Autowired MockMvc mvc;

    @Test
    void fraudulentCardHistoryProducesScoresAndAlerts() throws Exception {
        // Take the golden card whose riskiest event scores highest, and replay its whole history
        // under a new card id so no other test's state interferes.
        List<Golden.Event> golden = Golden.load();
        String riskiest = golden.stream().max(Comparator.comparingDouble(Golden.Event::score))
                .orElseThrow().txn().cardId();
        List<Golden.Event> history = golden.stream().filter(e -> e.txn().cardId().equals(riskiest)).toList();
        for (Golden.Event e : history) {
            Transaction t = e.txn();
            Transaction renamed = new Transaction(t.txnId(), "IT-" + t.cardId(), t.ts(), t.amount(), t.merchantId(),
                    t.mcc(), t.country(), t.homeCountry(), t.deviceId(), t.channel());
            kafka.send("transactions", renamed.cardId(), mapper.writeValueAsString(renamed));
        }
        kafka.flush();

        List<JsonNode> scores = drain("fraud-scores", "IT-" + riskiest, history.size());
        assertThat(scores).hasSize(history.size());
        // Same features + same model => the scores Kafka produced equal the Python golden scores.
        for (int i = 0; i < history.size(); i++) {
            assertThat(scores.get(i).get("score").asDouble()).isCloseTo(history.get(i).score(),
                    org.assertj.core.data.Offset.offset(1e-5));
        }
        List<JsonNode> alerts = drain("fraud-alerts", "IT-" + riskiest, 1);
        assertThat(alerts).isNotEmpty();
        assertThat(alerts.get(0).get("decision").asText()).isIn("REVIEW", "BLOCK");
        assertThat(alerts.get(0).get("reasons")).isNotEmpty();
    }

    @Test
    void poisonMessageGoesToDeadLetterTopic() throws Exception {
        kafka.send("transactions", "BAD", "this is not json");
        kafka.flush();
        try (Consumer<String, String> c = consumer("dlt-check")) {
            broker.consumeFromAnEmbeddedTopic(c, "transactions.DLT");
            ConsumerRecord<String, String> r = KafkaTestUtils.getSingleRecord(c, "transactions.DLT", Duration.ofSeconds(30));
            assertThat(r.value()).isEqualTo("this is not json");
        }
    }

    @Test
    void restEndpoints() throws Exception {
        mvc.perform(get("/api/model")).andExpect(status().isOk())
                .andExpect(jsonPath("$.model_version").isNotEmpty())
                .andExpect(jsonPath("$.features.length()").value(16));

        String ok = mapper.writeValueAsString(Map.of("txn_id", "R1", "card_id", "REST-1", "ts", 1_767_225_600_000L,
                "amount", 499.0, "merchant_id", "M1", "mcc", "5411", "country", "IN", "home_country", "IN",
                "device_id", "D1", "channel", "POS"));
        mvc.perform(post("/api/score").contentType(MediaType.APPLICATION_JSON).content(ok))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.decision").value("APPROVE"))
                .andExpect(jsonPath("$.score").isNumber());

        String bad = ok.replace("499.0", "-5.0");
        mvc.perform(post("/api/score").contentType(MediaType.APPLICATION_JSON).content(bad))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error").value("amount must be > 0"));
    }

    private Consumer<String, String> consumer(String group) {
        Map<String, Object> props = KafkaTestUtils.consumerProps(group, "true", broker);
        return new DefaultKafkaConsumerFactory<>(props, new StringDeserializer(), new StringDeserializer())
                .createConsumer();
    }

    /** Reads the topic until `expected` records for `key` arrive or 30 seconds pass. */
    private List<JsonNode> drain(String topic, String key, int expected) throws Exception {
        List<JsonNode> out = new ArrayList<>();
        try (Consumer<String, String> c = consumer("drain-" + topic + "-" + System.nanoTime())) {
            broker.consumeFromAnEmbeddedTopic(c, topic);
            long deadline = System.currentTimeMillis() + 30_000;
            while (out.size() < expected && System.currentTimeMillis() < deadline) {
                for (ConsumerRecord<String, String> r : c.poll(Duration.ofMillis(500))) {
                    if (key.equals(r.key())) out.add(mapper.readTree(r.value()));
                }
            }
        }
        return out;
    }
}
