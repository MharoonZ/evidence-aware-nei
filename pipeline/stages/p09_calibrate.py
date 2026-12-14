"""P09 - Fit one temperature on the easy calibration scores.

Only the calibration score file is read. The fitted temperature is later
applied unchanged to both final tests.
"""
import math

from scipy.optimize import minimize_scalar

from ..evaluator import evaluate, nll, unpack
from . import p08_score

ID = "P09"
NAME = "Temperature calibration"
DEPENDS = ["P08"]
CONFIG_KEYS = ["calibration", "metrics"]

TEMPERATURE = "artifacts/calibration/temperature.json"
SCORES = p08_score.score_file("calibration-easy")


def inputs(config):
    return [SCORES]


def run(ctx):
    settings = ctx.config["calibration"]
    scores = ctx.read(SCORES)
    if scores["dataset"] != settings["fit_on"]:
        raise AssertionError("Temperature may only be fitted on the easy calibration scores")
    if any(row["construction"] == "hard-related" for row in scores["rows"]):
        raise AssertionError("Hard NEI must not be used to fit the temperature")
    logits, labels = unpack(scores)

    low, high = settings["bounds"]
    result = minimize_scalar(lambda log_t: nll(logits, labels, math.exp(log_t)),
                             bounds=(math.log(low), math.log(high)), method="bounded", options={"xatol": 1e-12})
    if not result.success:
        raise RuntimeError("Temperature search did not converge")
    temperature = float(math.exp(result.x))
    if not temperature > 0:
        raise AssertionError("Temperature must be positive")

    bins = ctx.config["metrics"]["ece_bins"]
    before, after = evaluate(logits, labels, 1.0, bins), evaluate(logits, labels, temperature, bins)
    ctx.publish_json(TEMPERATURE, {
        "temperature": temperature, "method": settings["method"], "fitted_on": settings["fit_on"],
        "pairs": int(len(labels)), "objective": "mean negative log-likelihood",
        "search": {"bounds": [low, high], "optimizer": "scipy.optimize.minimize_scalar (bounded, on log T)",
                   "evaluations": int(result.nfev)},
        "nll_before": nll(logits, labels, 1.0), "nll_after": nll(logits, labels, temperature),
        "ece_before": before["metrics"]["ece"], "ece_after": after["metrics"]["ece"],
        "brier_before": before["metrics"]["brier"], "brier_after": after["metrics"]["brier"],
        "provisional": scores["provisional"]})
    return f"T = {temperature:.4f} on {len(labels)} calibration pairs"
