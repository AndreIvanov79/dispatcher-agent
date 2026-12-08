# Golden set for intake and extraction

One JSON file per case in `golden/`:

```json
{
  "input": "fixtures/emails/<file>.txt",   // path relative to tests/
  "expected": { ...ExtractedLoad... },     // dispatch.extraction.schema.ExtractedLoad
  "notes": "what the case covers, scoring caveats"
}
```

Rules:
- Inputs must be anonymized (no real people, phones, emails, street addresses, MC numbers).
- `expected` is reviewed by a person; never regenerate it from model output.
- Phase 1 adds the scorer: per-field accuracy, classification accuracy and the
  share of loads routed to human review. Target thresholds are agreed with the dispatchers.
