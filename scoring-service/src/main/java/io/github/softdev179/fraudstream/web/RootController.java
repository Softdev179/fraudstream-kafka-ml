package io.github.softdev179.fraudstream.web;

import java.util.LinkedHashMap;
import java.util.Map;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

/** What a person sees when they open the service's bare URL: what it is and where to go. */
@RestController
public class RootController {

    private final String demoUrl;

    public RootController(@Value("${DEMO_URL:https://ai-portfolio-spx6.onrender.com}") String demoUrl) {
        this.demoUrl = demoUrl;
    }

    @GetMapping("/")
    public Map<String, Object> root() {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("service", "FraudStream scoring API");
        out.put("what", "Scores card transactions for fraud in real time: 16 streaming features per card, "
                + "an XGBoost model served with ONNX Runtime, cost-based approve/review/block thresholds.");
        out.put("try_it", demoUrl + "/#fraud");
        out.put("source", "https://github.com/Softdev179/fraudstream-kafka-ml");
        out.put("endpoints", Map.of(
                "GET /api/model", "model version and thresholds",
                "POST /api/score", "score one transaction",
                "POST /api/score/explain", "score plus the named feature values",
                "GET /actuator/health", "liveness"));
        return out;
    }
}
