package io.github.softdev179.fraudstream;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.options;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import io.github.softdev179.fraudstream.kafka.TransactionListener;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.context.ApplicationContext;
import org.springframework.http.MediaType;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.web.servlet.MockMvc;

/** The free-tier deployment profile: starts with no Kafka broker and scores over REST. */
@SpringBootTest
@AutoConfigureMockMvc
@ActiveProfiles("render")
class RestOnlyProfileTest {

    @Autowired MockMvc mvc;
    @Autowired ApplicationContext ctx;

    static String txn(String id, long ts, double amount, String country) {
        return """
                {"txn_id":"%s","card_id":"card-demo-1","ts":%d,"amount":%s,"merchant_id":"m-1",
                 "mcc":"5411","country":"%s","home_country":"IN","device_id":"d-1","channel":"POS"}"""
                .formatted(id, ts, amount, country);
    }

    @Test
    void noKafkaBeansAreCreated() {
        assertThat(ctx.getBeanNamesForType(KafkaTemplate.class)).isEmpty();
        assertThat(ctx.getBeanNamesForType(TransactionListener.class)).isEmpty();
    }

    @Test
    void explainReturnsDecisionAndNamedFeatures() throws Exception {
        long t0 = 1_767_225_600_000L;
        mvc.perform(post("/api/score/explain").contentType(MediaType.APPLICATION_JSON).content(txn("t1", t0, 450.0, "IN")))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.result.decision").exists())
                .andExpect(jsonPath("$.result.score").isNumber())
                .andExpect(jsonPath("$.features.length()").value(16));
        // The second transaction on the same card sees the first one in its streaming features.
        mvc.perform(post("/api/score/explain").contentType(MediaType.APPLICATION_JSON)
                        .content(txn("t2", t0 + 60_000, 300.0, "IN")))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.result.txn_id").value("t2"));
    }

    @Test
    void invalidTransactionIsA400() throws Exception {
        mvc.perform(post("/api/score").contentType(MediaType.APPLICATION_JSON).content(txn("t3", 1, -5, "IN")))
                .andExpect(status().isBadRequest());
    }

    @Test
    void modelInfoAndHealthAreUp() throws Exception {
        mvc.perform(get("/api/model")).andExpect(status().isOk());
        mvc.perform(get("/actuator/health")).andExpect(status().isOk());
    }

    @Test
    void browserCanPollHealth() throws Exception {
        // Regression: actuator has its own CORS config, separate from WebMvcConfigurer.
        mvc.perform(get("/actuator/health").header("Origin", "https://ai-portfolio.onrender.com"))
                .andExpect(status().isOk())
                .andExpect(header().exists("Access-Control-Allow-Origin"));
    }

    @Test
    void rootDescribesTheServiceInsteadOf404() throws Exception {
        mvc.perform(get("/")).andExpect(status().isOk())
                .andExpect(jsonPath("$.service").value("FraudStream scoring API"))
                .andExpect(jsonPath("$.try_it").exists());
    }

    @Test
    void browserPreflightIsAllowed() throws Exception {
        mvc.perform(options("/api/score/explain").header("Origin", "https://ai-portfolio.onrender.com")
                        .header("Access-Control-Request-Method", "POST")
                        .header("Access-Control-Request-Headers", "content-type"))
                .andExpect(status().isOk())
                .andExpect(header().exists("Access-Control-Allow-Origin"));
    }
}
