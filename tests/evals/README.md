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

Scoring (`dispatch.extraction.scoring`): every scored field counts once (top-level
fields, each expected reference, each field of each stop); a correct null counts, an
invented value does not. Free text (special instructions) is not scored. The phase 1
target is 95% of fields across the set.

Intake labels live in `intake.json` (file → category).

Run against your configured models (costs money, one call per case):

    uv run dispatch-spike eval extraction      # field accuracy, per case and overall
    uv run dispatch-spike eval intake          # classification accuracy
    uv run dispatch-spike eval extraction --offline   # the wiring, no API calls

Inputs added so far are synthetic or anonymized; the rate confirmation case was
written for the tests and should be reviewed by a dispatcher. Real (anonymized)
emails from the mailbox are the next cases to add.
