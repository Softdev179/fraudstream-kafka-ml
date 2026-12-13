package io.github.softdev179.fraudstream;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.PropertyNamingStrategies;
import io.github.softdev179.fraudstream.core.Transaction;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;

/** Loads golden_features.json written by `python -m fraudml.train --publish`. */
public final class Golden {

    public record Event(Transaction txn, double[] features, double score) {
    }

    public static final ObjectMapper MAPPER = new ObjectMapper()
            .setPropertyNamingStrategy(PropertyNamingStrategies.SNAKE_CASE);

    public static List<Event> load() throws IOException {
        try (InputStream in = Golden.class.getResourceAsStream("/golden_features.json")) {
            if (in == null) throw new IllegalStateException("golden_features.json missing: run the training job with --publish");
            JsonNode root = MAPPER.readTree(in);
            List<Event> events = new ArrayList<>();
            for (JsonNode n : root) {
                Transaction t = MAPPER.treeToValue(n.get("txn"), Transaction.class);
                double[] f = new double[n.get("features").size()];
                for (int i = 0; i < f.length; i++) f[i] = n.get("features").get(i).asDouble();
                events.add(new Event(t, f, n.get("score").asDouble()));
            }
            return events;
        }
    }

    private Golden() {
    }
}
