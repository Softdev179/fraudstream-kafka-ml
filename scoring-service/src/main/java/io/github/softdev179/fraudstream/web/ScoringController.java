package io.github.softdev179.fraudstream.web;

import io.github.softdev179.fraudstream.core.Transaction;
import io.github.softdev179.fraudstream.model.ModelMetadata;
import io.github.softdev179.fraudstream.scoring.ScoreResult;
import io.github.softdev179.fraudstream.scoring.ScoringService;
import java.util.Map;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

/**
 * Synchronous scoring for callers that need an answer inside the authorisation request
 * (the payment switch has a few hundred milliseconds), plus model information.
 * The Kafka path is for asynchronous monitoring of every transaction.
 */
@RestController
@RequestMapping("/api")
public class ScoringController {

    private final ScoringService scoring;

    public ScoringController(ScoringService scoring) {
        this.scoring = scoring;
    }

    @PostMapping("/score")
    public ScoreResult score(@RequestBody Transaction t) {
        return scoring.score(t);
    }

    /** Same scoring, plus the named feature values: what the demo UI shows step by step. */
    @PostMapping("/score/explain")
    public ScoringService.Explained explain(@RequestBody Transaction t) {
        return scoring.explain(t);
    }

    @GetMapping("/model")
    public ModelMetadata model() {
        return scoring.modelInfo();
    }

    @ExceptionHandler(IllegalArgumentException.class)
    ResponseEntity<Map<String, String>> badRequest(IllegalArgumentException e) {
        return ResponseEntity.badRequest().body(Map.of("error", e.getMessage()));
    }
}
