## Deployment: rolled back automatically

The candidate `e131435` (branch `demo/broken-image`) was stopped and was **not** promoted.
The stable version (`a5fa2dd`) stayed in service the whole time; its health check after the rollback returned HTTP 200.


## Failure triage: deployment of e131435

**Category: Missing dependency or file** (signature `missing-module`, similarity 0.99)

- **Likely cause:** A module, package or data file that the code needs is not present in this environment.
- **Recommended recovery:** If it happens only in the container, the file is missing from the image: check the COPY lines of the Dockerfile and .dockerignore. If it is a package, add it to requirements-lock.txt. Keep the stable image in service until the image is rebuilt.
- **Matched log line:** `Error: ENOENT: no such file or directory, open '/app/artifacts/model.json'`

Other candidates: Deployment: container exits on start (0.76); Deployment: health check (0.31).

_Classified locally with TF-IDF and cosine similarity against 53 labelled examples of 13 failure types (ci/failure_kb.json)._

### Language-model analysis

Not performed. No ANTHROPIC_API_KEY secret is configured, so the language model was not called.

<details><summary>Log excerpt used (3 lines)</summary>

```text
health check failed: container nei-candidate is not running (status=exited 1); it exited with code 1 before the health check passed
Error: ENOENT: no such file or directory, open '/app/artifacts/model.json'
  code: 'ENOENT',
```

</details>


Run: https://github.com/MharoonZ/evidence-aware-nei/actions/runs/49294761937
