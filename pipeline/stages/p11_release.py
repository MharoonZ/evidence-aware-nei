"""P11 - Verify the evaluation replay, then assemble the research package.

The package is built only when all 16 replayed values match the originals,
and only when the privacy scan of its contents finds nothing.
"""
import io
import json
import platform
import re
import zipfile

import numpy
import scipy
import sklearn

from ..common import PACKAGE_DIR, sha256_bytes
from ..validator import replay
from . import p01_import, p02_splits, p05_review, p06_freeze, p07_train, p08_score, p09_calibrate, p10_evaluate

ID = "P11"
NAME = "Reproduction check and research package"
DEPENDS = ["P10"]
CONFIG_KEYS = ["reproducibility", "metrics", "dataset", "class_order", "seed", "run_id"]

BUNDLE = "artifacts/release/replay-bundle.json"
REPRODUCTION = "artifacts/release/reproduction-report.json"
SCAN = "artifacts/release/package-scan.json"
MANIFEST = "artifacts/release/release-manifest.json"
PACKAGE = "artifacts/release/research-package.zip"

CONTENTS = ([p02_splits.MANIFEST, p05_review.ADJUDICATED, p06_freeze.EASY_TEST, p06_freeze.HARD_TEST,
             p06_freeze.CALIBRATION, p06_freeze.REPORT, p07_train.MODEL, p07_train.SUMMARY, p07_train.VALIDATION,
             p08_score.THROUGHPUT, p09_calibrate.TEMPERATURE, p10_evaluate.METRICS_FILE, p10_evaluate.ERRORS]
            + [p08_score.score_file(name) for name in p08_score.DATASETS] + list(p10_evaluate.PLOTS.values()))

# Files that must never be packaged: reviewer names and what users typed into the workbench.
FORBIDDEN_NAMES = ("reviews.json", "workbench-history.json", ".env", "id_rsa")
PATTERNS = {
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "access key": re.compile(r"\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})"),
    "credential assignment": re.compile(r"(?i)\b(?:api[_-]?key|secret[_-]?key|password|passwd|access[_-]?token|auth[_-]?token)\b\"?\s*[:=]\s*\"?[^\s\",]{6,}"),
    "email address": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
    "personal folder path": re.compile(r"(?i)(?:[a-z]:\\\\?users\\\\?[^\\\s\"]+|/(?:home|Users)/[^/\s\"]+)"),
}


def inputs(config):
    return CONTENTS + [p01_import.CORPUS]


def scan(files, public_emails=frozenset()):
    """Return (findings, public). An email address printed in a public SciFact abstract is
    part of the published dataset, not a private record; it is listed but does not fail the scan."""
    findings, public = [], []
    for name, data in files.items():
        if any(name.endswith(bad) for bad in FORBIDDEN_NAMES):
            findings.append({"file": name, "problem": "file is not permitted in the package"})
        if name.endswith(".joblib"):
            continue
        content = data.decode("utf-8", errors="replace")
        for problem, pattern in PATTERNS.items():
            for match in pattern.finditer(content):
                if problem == "email address" and match.group(0).lower() in public_emails:
                    public.append({"file": name, "position": match.start()})
                else:
                    findings.append({"file": name, "problem": problem, "position": match.start()})
    return findings, public


def package_readme(config, reproduction, provisional):
    status = ("PROVISIONAL REHEARSAL. The hard NEI pairs in this package were not reviewed by people. "
              "The numbers show that the pipeline runs; they are not research results.\n\n") if provisional else ""
    return (f"Evidence Aware NEI Detection - research package\nRun: {config['run_id']}   Seed: {config['seed']}\n\n{status}"
            "Contents\n"
            "  data/split-manifest.json          claim, group and split of every claim\n"
            "  data/frozen/                      easy test, hard test, calibration set and the freeze checks\n"
            "  data/hard/adjudicated.json        review outcome per hard NEI candidate (reviewers shown as R1, R2)\n"
            "  artifacts/model.json              trained TF-IDF + logistic regression model\n"
            "  artifacts/scores/                 raw scores with labels and pair IDs\n"
            "  artifacts/calibration/            fitted temperature\n"
            "  artifacts/evaluation/             16 metric values, plots and the hard NEI error table\n"
            "  artifacts/release/                replay bundle and reproduction report\n"
            "  run-config.json                   settings of this run\n\n"
            "Reproducing the evaluation\n"
            "  From the project folder:  python -m pipeline replay --bundle <path to replay-bundle.json>\n"
            "  The replay recomputes the 16 values from the saved scores and temperature. It does not retrain.\n"
            f"  Reference result: {reproduction['values_passed']} of {reproduction['expected_values']} values within "
            f"{reproduction['tolerance']}.\n\n"
            "Data: SciFact (Wadden et al., 2020). See DATA_ATTRIBUTION.md for sources and licences.\n")


def run(ctx):
    config = ctx.config
    metrics = ctx.read(p10_evaluate.METRICS_FILE)
    temperature = ctx.read(p09_calibrate.TEMPERATURE)
    scores = {"easy": ctx.read(p08_score.score_file("easy-test")), "hard": ctx.read(p08_score.score_file("hard-test"))}
    provisional = metrics["provisional"]

    bundle = {
        "schema_version": 1, "run_id": config["run_id"], "seed": config["seed"], "dataset": config["dataset"],
        "model": metrics["model"], "class_order": config["class_order"], "metric_settings": config["metrics"],
        "tolerance": config["reproducibility"]["tolerance"], "provisional": provisional,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": numpy.__version__, "scipy": scipy.__version__},
        "temperature": temperature["temperature"],
        "scores": {test: [{"id": r["id"], "label": r["label"], "logits": r["logits"]} for r in saved["rows"]]
                   for test, saved in scores.items()},
        "original_metrics": metrics["metrics"],
    }
    ctx.publish_json(BUNDLE, bundle)

    # The validator reads the bundle back from disk, exactly as a second person would.
    reproduction = replay(ctx.read(BUNDLE))
    ctx.publish_json(REPRODUCTION, reproduction)
    if not reproduction["passed"]:
        raise RuntimeError(f"Reproduction failed: {reproduction['values_passed']} of {reproduction['expected_values']} values "
                           f"within {reproduction['tolerance']}. The research package was not built.")

    files = {relative: (ctx.root / relative).read_bytes() for relative in CONTENTS + [BUNDLE, REPRODUCTION]}
    files["run-config.json"] = json.dumps(config, indent=1).encode("utf-8")
    files["README.txt"] = package_readme(config, reproduction, provisional).encode("utf-8")
    files["DATA_ATTRIBUTION.md"] = (PACKAGE_DIR.parent / "DATA_ATTRIBUTION.md").read_bytes()

    corpus_text = (ctx.root / p01_import.CORPUS).read_text(encoding="utf-8")
    public_emails = frozenset(m.group(0).lower() for m in PATTERNS["email address"].finditer(corpus_text))
    findings, public = scan(files, public_emails)
    ctx.publish_json(SCAN, {"files_scanned": len(files), "checks": list(PATTERNS) + ["forbidden file names"],
                            "findings": findings, "passed": not findings,
                            "addresses_printed_in_public_abstracts": public,
                            "note": "Contact addresses that appear in the public SciFact abstracts are dataset text and are "
                                    "reported separately; any other address fails the scan."})
    if findings:
        raise RuntimeError(f"Privacy scan found {len(findings)} problem(s); see {SCAN}. The research package was not built.")

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle_zip:
        for name in sorted(files):
            info = zipfile.ZipInfo("research-package/" + name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            bundle_zip.writestr(info, files[name])
    ctx.store.publish_bytes(PACKAGE, archive.getvalue())
    ctx.publish_json(MANIFEST, {
        "run_id": config["run_id"], "provisional": provisional, "package": PACKAGE,
        "package_sha256": sha256_bytes(archive.getvalue()), "package_bytes": len(archive.getvalue()),
        "reproduction_passed": True, "privacy_scan_passed": True,
        "files": [{"path": name, "bytes": len(files[name]), "sha256": sha256_bytes(files[name])} for name in sorted(files)]})
    label = " (provisional)" if provisional else ""
    return f"replay {reproduction['values_passed']}/{reproduction['expected_values']} within tolerance; package of {len(files)} files{label}"
