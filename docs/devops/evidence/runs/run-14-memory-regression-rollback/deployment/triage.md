## Failure triage: deployment of 871266f

**Category: Deployment: performance anomaly** (signature `latency-anomaly`, similarity 0.72)

- **Likely cause:** The new version is healthy but clearly slower or heavier than the version in service under the same load.
- **Recommended recovery:** Automatic rollback applies. Look for work added to the request path (blocking calls, files re-read per request, larger model). If the increase is intended, raise the limits in ci/anomaly.py in the same change and explain why.
- **Matched log line:** `anomaly: 70% of candidate samples flagged by IsolationForest and candidate memory 84 MiB is 1.29 times the stable baseline 65 MiB (+19 MiB)`

_Classified locally with TF-IDF and cosine similarity against 53 labelled examples of 13 failure types (ci/failure_kb.json)._

### Language-model analysis

Not performed. No ANTHROPIC_API_KEY secret is configured, so the language model was not called.

<details><summary>Log excerpt used (1 lines)</summary>

```text
anomaly: 70% of candidate samples flagged by IsolationForest and candidate memory 84 MiB is 1.29 times the stable baseline 65 MiB (+19 MiB)
```

</details>
