"""Health check, smoke test and resource sampling of one running container.

    python ci/smoke.py <base-url> <container-name> <output.json> [batches]

1. Waits until GET /api/health answers, and stops early if the container has exited.
2. Smoke test: health, summary, the home page and one prediction with a known claim.
3. Load: <batches> batches of predictions. Each batch lasts as long as one "docker stats"
   reading (at least 5 requests) and gives one sample: median latency, CPU and memory.
Exit code 0 = healthy; 1 = failed (the reason is printed on a line that starts with
"health check failed" or "smoke test failed", which the triage step reads).
Standard library only.
"""
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

CLAIM = "Vitamin D supplementation reduces the risk of respiratory infections."
EVIDENCE = "In this randomized trial, participants who received vitamin D had fewer acute respiratory infections than the placebo group."


def call(url, payload=None, timeout=10):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body, status = response.read(), response.status
    except urllib.error.HTTPError as error:
        body, status = error.read(), error.code
    return status, body, (time.perf_counter() - started) * 1000


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True).stdout.strip()


def stats(name):
    raw = docker("stats", "--no-stream", "--format", "{{.CPUPerc}};{{.MemUsage}}", name)
    cpu, memory = raw.split(";")
    value, unit = memory.split("/")[0].strip()[:-3], memory.split("/")[0].strip()[-3:]
    factor = {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}[unit]
    return float(cpu.rstrip("%")), float(value) * factor


def fail(message):
    print(message)
    sys.exit(1)


def main():
    base, name, output = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
    batches = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    started = time.perf_counter()
    for attempt in range(1, 31):
        state = docker("inspect", "--format", "{{.State.Status}} {{.State.ExitCode}}", name)
        if not state.startswith("running"):
            fail(f"health check failed: container {name} is not running (status={state or 'missing'}); it exited with code {state.split()[-1] if state else '?'} before the health check passed")
        try:
            status, body, _ = call(base + "/api/health", timeout=3)
            if status == 200 and json.loads(body).get("status") == "ok":
                break
            last = f"HTTP {status} from /api/health"
        except (OSError, ValueError) as error:
            last = f"{type(error).__name__}: {error}"
        time.sleep(1)
    else:
        fail(f"health check failed: {last} after 30 attempts")
    ready = time.perf_counter() - started
    print(f"healthy after {ready:.1f} s ({attempt} attempt(s))")

    status, body, _ = call(base + "/api/summary")
    if status != 200:
        fail(f"smoke test failed: /api/summary returned {status}")
    status, body, _ = call(base + "/")
    if status != 200 or b"<html" not in body.lower():
        fail(f"smoke test failed: home page returned {status}")
    status, body, _ = call(base + "/api/predict", {"claim": CLAIM, "evidence": EVIDENCE})
    if status != 200:
        fail(f"smoke test failed: /api/predict returned {status}: {body[:200].decode(errors='replace')}")
    prediction = json.loads(body)
    total = sum(prediction.get("probabilities", {}).values())
    if prediction.get("label") not in ("SUPPORT", "REFUTE", "NEI") or abs(total - 1) > 1e-6:
        fail(f"smoke test failed: prediction label missing or probabilities sum to {total}")
    print(f"smoke test passed: label {prediction['label']}, probabilities sum to {total:.6f}")

    samples, sent = [], 0
    for _ in range(batches):
        latencies, reading = [], {}
        sampler = threading.Thread(target=lambda: reading.update(value=stats(name)))
        sampler.start()  # "docker stats" takes about two seconds; requests are sent while it measures
        while sampler.is_alive() or len(latencies) < 5:
            status, _, ms = call(base + "/api/predict", {"claim": CLAIM, "evidence": EVIDENCE})
            if status != 200:
                fail(f"smoke test failed: /api/predict returned {status} under load")
            latencies.append(ms)
        sampler.join()
        cpu, memory = reading["value"]
        sent += len(latencies)
        samples.append({"latency_ms": round(statistics.median(latencies), 2), "cpu_pct": cpu, "mem_mib": round(memory, 2)})
    result = {"container": name, "ready_s": round(ready, 2), "label": prediction["label"], "requests": sent, "samples": samples,
              "median_latency_ms": statistics.median(s["latency_ms"] for s in samples), "median_mem_mib": statistics.median(s["mem_mib"] for s in samples)}
    with open(output, "w", encoding="utf8") as handle:
        json.dump(result, handle, indent=2)
    print(f"load: {sent} predictions, median latency {result['median_latency_ms']:.1f} ms, median memory {result['median_mem_mib']:.1f} MiB")


if __name__ == "__main__":
    main()
