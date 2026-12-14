"""Anomaly detection for the pipeline, with scikit-learn (already a project dependency).

    python ci/anomaly.py runs <runs.json> <current-run-id> <output-dir>
    python ci/anomaly.py canary <stable-samples.json> <candidate-samples.json> <output-dir>

runs    Looks at the duration of earlier runs of the same workflow and says whether the
        current run is unusually slow. With 20 or more earlier runs an IsolationForest is
        used; with 5 to 19 a robust z-score (median and MAD); with fewer, nothing is
        claimed. Advisory: exit code is always 0.

canary  Compares resource samples of the candidate container with samples of the stable
        container taken under the same load in the same job. An IsolationForest is fitted
        on the stable samples and scores the candidate samples. Its verdict counts only
        together with a shift of the medians that matters in practice, so that noise on a
        shared runner does not block a deploy; very large shifts count on their own.
        Exit code 1 means "anomalous: do not promote".
"""
import json
import pathlib
import statistics
import sys

import numpy as np
from sklearn.ensemble import IsolationForest

# Canary limits. A candidate is anomalous if any line is true.
LATENCY_RATIO_HARD = 3.0    # median latency at least 3 times the stable median
MEMORY_RATIO_HARD = 1.5     # median memory at least 1.5 times the stable median
FLAGGED_SHARE = 0.5         # more than half of the samples flagged by the forest ...
LATENCY_RATIO_SOFT = 1.5    # ... and median latency at least 1.5 times the stable median,
MEMORY_RATIO_SOFT = 1.15    # ... or median memory at least 1.15 times the stable median
MIN_LATENCY_MS = 20.0       # differences below these two values are treated as noise
MIN_MEMORY_MIB = 10.0


def write(out, name, lines, data):
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (out / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    print("\n".join(lines))


def runs(path, current_id, out):
    history = json.loads(pathlib.Path(path).read_text(encoding="utf8"))
    current = next((r for r in history if str(r["id"]) == str(current_id)), None)
    earlier = [r for r in history if str(r["id"]) != str(current_id) and r.get("conclusion") == "success" and r.get("duration_s")]
    lines = ["## Pipeline duration check", ""]
    data = {"earlier_successful_runs": len(earlier), "method": None, "anomalous": None}
    if current is None or not current.get("duration_s"):
        lines.append("The duration of the current run is not available yet.")
    elif len(earlier) < 5:
        lines.append(f"Only {len(earlier)} earlier successful run(s) of this workflow exist. At least 5 are needed before a run is called unusual, so nothing is claimed. Current run so far: {current['duration_s']:.0f} s.")
    else:
        values = np.array([r["duration_s"] for r in earlier], dtype=float)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median))) or 1.0
        z = 0.6745 * (current["duration_s"] - median) / mad
        if len(earlier) >= 20:
            forest = IsolationForest(n_estimators=200, contamination="auto", random_state=42).fit(values.reshape(-1, 1))
            flagged = forest.predict([[current["duration_s"]]])[0] == -1
            data["method"] = "IsolationForest"
            anomalous = bool(flagged and current["duration_s"] > median)
        else:
            data["method"] = "robust z-score (median, MAD)"
            anomalous = bool(z > 3.5)
        data.update(anomalous=anomalous, median_s=median, current_s=current["duration_s"], robust_z=round(float(z), 2))
        lines += [f"| Earlier successful runs | Median duration | Fastest | Slowest | This run so far | Robust z | Method |", "|---|---|---|---|---|---|---|",
                  f"| {len(earlier)} | {median:.0f} s | {values.min():.0f} s | {values.max():.0f} s | {current['duration_s']:.0f} s | {z:.1f} | {data['method']} |", "",
                  "**Unusually slow run.** Check for a cache miss (dependency or Docker layer cache), a hanging test, or a slow runner before blaming the change."
                  if anomalous else "Duration is within the normal range of earlier runs."]
    write(out, "duration", lines, data)


def canary(stable_path, candidate_path, out):
    stable = json.loads(pathlib.Path(stable_path).read_text(encoding="utf8"))["samples"]
    candidate = json.loads(pathlib.Path(candidate_path).read_text(encoding="utf8"))["samples"]
    features = ("latency_ms", "cpu_pct", "mem_mib")
    matrix = lambda rows: np.array([[r[f] for f in features] for r in rows], dtype=float)
    med = lambda rows, f: statistics.median(r[f] for r in rows)
    forest = IsolationForest(n_estimators=200, contamination="auto", random_state=42).fit(matrix(stable))
    share = float((forest.predict(matrix(candidate)) == -1).mean())
    latency_ratio = med(candidate, "latency_ms") / max(med(stable, "latency_ms"), 1e-9)
    memory_ratio = med(candidate, "mem_mib") / max(med(stable, "mem_mib"), 1e-9)
    material = med(candidate, "latency_ms") - med(stable, "latency_ms") >= MIN_LATENCY_MS
    reasons = []
    if latency_ratio >= LATENCY_RATIO_HARD and material:
        reasons.append(f"candidate median latency {med(candidate, 'latency_ms'):.1f} ms is {latency_ratio:.1f} times the stable baseline {med(stable, 'latency_ms'):.1f} ms")
    if memory_ratio >= MEMORY_RATIO_HARD:
        reasons.append(f"candidate memory {med(candidate, 'mem_mib'):.0f} MiB is {memory_ratio:.1f} times the stable baseline {med(stable, 'mem_mib'):.0f} MiB")
    memory_gain = med(candidate, "mem_mib") - med(stable, "mem_mib")
    if share > FLAGGED_SHARE and not reasons:
        # The forest alone is not trusted: on a shared runner it also flags samples of an
        # unchanged version. It decides only together with a shift that matters in practice.
        if latency_ratio >= LATENCY_RATIO_SOFT and material:
            reasons.append(f"{share:.0%} of candidate samples flagged by IsolationForest and median latency is {latency_ratio:.1f} times the stable baseline")
        elif memory_ratio >= MEMORY_RATIO_SOFT and memory_gain >= MIN_MEMORY_MIB:
            reasons.append(f"{share:.0%} of candidate samples flagged by IsolationForest and candidate memory {med(candidate, 'mem_mib'):.0f} MiB is {memory_ratio:.2f} times the stable baseline {med(stable, 'mem_mib'):.0f} MiB (+{memory_gain:.0f} MiB)")
    lines = ["## Canary analysis: candidate against stable", "",
             "| Metric (median of samples) | Stable | Candidate | Ratio |", "|---|---|---|---|",
             f"| Prediction latency | {med(stable, 'latency_ms'):.1f} ms | {med(candidate, 'latency_ms'):.1f} ms | {latency_ratio:.2f} |",
             f"| Container CPU | {med(stable, 'cpu_pct'):.1f} % | {med(candidate, 'cpu_pct'):.1f} % | |",
             f"| Container memory | {med(stable, 'mem_mib'):.1f} MiB | {med(candidate, 'mem_mib'):.1f} MiB | {memory_ratio:.2f} |", "",
             f"IsolationForest fitted on {len(stable)} stable samples flagged {share:.0%} of the {len(candidate)} candidate samples as outliers.", ""]
    lines += [f"anomaly: {r}" for r in reasons] or ["No anomaly: the candidate behaves like the stable version under the same load."]
    write(out, "canary", lines, {"anomalous": bool(reasons), "reasons": reasons, "flagged_share": share, "latency_ratio": latency_ratio, "memory_ratio": memory_ratio,
                                  "stable_samples": len(stable), "candidate_samples": len(candidate)})
    return 1 if reasons else 0


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "runs":
        runs(sys.argv[2], sys.argv[3], pathlib.Path(sys.argv[4]))
    else:
        sys.exit(canary(sys.argv[2], sys.argv[3], pathlib.Path(sys.argv[4])))
