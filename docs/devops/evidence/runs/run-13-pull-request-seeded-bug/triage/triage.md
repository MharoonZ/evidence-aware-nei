## Failure triage: failed job(s): Static checks and tests

**Category: Failing test** (signature `test-assertion`, similarity 0.39)

- **Likely cause:** A test assertion failed: the code under test no longer behaves as the test expects.
- **Recommended recovery:** Do not deploy this commit. Open the failing test named in the log, reproduce it locally with npm test, and fix the code (or the test if the requirement changed). The previous image tagged stable stays in service.
- **Matched log line:** `# fail 3`

Other candidates: Dependency installation (0.35); Workflow configuration (0.26).

_Classified locally with TF-IDF and cosine similarity against 53 labelled examples of 13 failure types (ci/failure_kb.json)._

### Language-model analysis

Not performed. No ANTHROPIC_API_KEY secret is configured, so the language model was not called.

<details><summary>Log excerpt used (21 lines)</summary>

```text
    # Subtest: Rejects invalid input, invalid JSON, wrong content type and cross-origin requests
    ok 4 - Rejects invalid input, invalid JSON, wrong content type and cross-origin requests
    not ok 6 - Predicts, saves history and exports probabilities
      failureType: 'testCodeFailure'
      error: |-
      name: 'AssertionError'
    # Subtest: Serves the evaluation, plots and error table when the pipeline has produced them
    ok 9 - Serves the evaluation, plots and error table when the pipeline has produced them
    # Subtest: Provides the split manifest and explicit not-found errors
    ok 11 - Provides the split manifest and explicit not-found errors
not ok 1 - HTTP API integration
  failureType: 'subtestsFailed'
  error: '1 subtest failed'
  code: 'ERR_TEST_FAILURE'
not ok 7 - Temperature scaling keeps the predicted label and softens confidence when T > 1
  failureType: 'testCodeFailure'
  error: |-
  name: 'AssertionError'
# Subtest: Portable inference handles unseen words and Unicode without invalid probabilities
ok 9 - Portable inference handles unseen words and Unicode without invalid probabilities
# fail 3
```

</details>
