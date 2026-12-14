"""ReproducibilityValidator: recompute the evaluation from a replay bundle and compare.

Nothing is retrained and the temperature is not refitted. The saved raw scores
and the saved temperature go through the same Evaluator, and each of the 16
values is matched to its original by model, test, calibration state and metric.
"""
import numpy as np

from .evaluator import metric_table


def key(row):
    return (row["model"], row["test"], row["calibration"], row["metric"])


def replay(bundle):
    order = bundle["class_order"]
    scores = {}
    for test, rows in bundle["scores"].items():
        logits = np.array([r["logits"] for r in rows], dtype=np.float64)
        labels = np.array([order.index(r["label"]) for r in rows], dtype=np.int64)
        scores[test] = (logits, labels)
    reproduced = {key(r): r["value"] for r in
                  metric_table(bundle["model"], scores, bundle["temperature"], bundle["metric_settings"]["ece_bins"])}
    tolerance = bundle["tolerance"]
    rows = []
    for original in bundle["original_metrics"]:
        value = reproduced.get(key(original))
        difference = None if value is None else abs(value - original["value"])
        rows.append({"model": original["model"], "test": original["test"], "calibration": original["calibration"],
                     "metric": original["metric"], "original": original["value"], "reproduced": value,
                     "difference": difference, "passed": difference is not None and difference <= tolerance})
    expected = len(bundle["scores"]) * 2 * len(bundle["metric_settings"]["names"])
    passed = len(rows) == expected and all(r["passed"] for r in rows)
    return {"run_id": bundle["run_id"], "tolerance": tolerance, "expected_values": expected, "compared": len(rows),
            "values_passed": sum(1 for r in rows if r["passed"]),
            "max_difference": max((r["difference"] for r in rows if r["difference"] is not None), default=None),
            "passed": passed, "retrained": False, "temperature_refitted": False,
            "provisional": bundle["provisional"], "rows": rows}
