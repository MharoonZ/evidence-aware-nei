"""Recovery test for NFR-02.

Runs the whole pipeline in a separate temporary workspace, interrupts P09
before its checkpoint is committed, restarts the run, and checks that no
completed stage was executed again. The working data of the project is not
touched; only the evidence report is saved to it.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import tempfile

from .common import read_json
from .controller import PipelineController
from .store import atomic_write

REPORT = "artifacts/release/recovery-report.json"
INTERRUPTED = "P09"


def review_policy_for(root):
    """Use the real reviews when the main workspace has a completed two-reviewer adjudication."""
    adjudicated = root / "data/hard/adjudicated.json"
    if adjudicated.is_file() and (root / "data/hard/reviews.json").is_file() and not read_json(adjudicated)["provisional"]:
        return "two-reviewer"
    return "provisional-unreviewed"


def run_recovery_test(root, echo=print):
    policy = review_policy_for(root)
    workspace = Path(tempfile.mkdtemp(prefix="nei-recovery-"))
    try:
        shutil.copytree(root / "data/raw", workspace / "data/raw")
        if policy == "two-reviewer":
            (workspace / "data/hard").mkdir(parents=True)
            shutil.copy2(root / "data/hard/reviews.json", workspace / "data/hard/reviews.json")

        echo(f"Run 1: interrupting {INTERRUPTED} before its checkpoint is committed")
        first = PipelineController(workspace, policy).run(fail_at=INTERRUPTED, echo=lambda line: echo("  " + line))
        after_first = {row["id"]: row for row in PipelineController(workspace, policy).status()}
        echo("Run 2: restarting the same run")
        second_controller = PipelineController(workspace, policy)
        second = second_controller.run(echo=lambda line: echo("  " + line))
        after_second = {row["id"]: row for row in second_controller.status()}
    finally:
        shutil.rmtree(workspace, ignore_errors=True)

    order = second_controller.order
    before = order[:order.index(INTERRUPTED)]
    after = order[order.index(INTERRUPTED):]
    reexecuted = sorted(set(first["executed"]) & set(second["executed"]))
    checks = {
        "run_1_completed_P01_to_P08": first["executed"] == before,
        "run_1_interrupted_P09": first["failed"] == [INTERRUPTED] and after_first[INTERRUPTED]["status"] == "FAILED",
        "run_2_skipped_P01_to_P08": second["skipped"] == before,
        "run_2_executed_P09_to_P11": second["executed"] == after,
        "no_completed_stage_reexecuted": not reexecuted,
        "run_2_finished_all_stages": second["complete"],
    }
    report = {
        "requirement": "NFR-02 Reliability and Recoverability",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "workspace": "separate temporary copy of data/raw; removed after the test",
        "review_policy": policy, "interrupted_stage": INTERRUPTED,
        "completed_stages_reexecuted": len(reexecuted),
        "execution_counts": {stage: after_second[stage]["executions"] for stage in order},
        "checks": checks, "passed": all(checks.values()),
        "run_1": [{"stage": e["stage"], "event": e["event"], "reason": e["reason"]} for e in first["events"]],
        "run_2": [{"stage": e["stage"], "event": e["event"], "reason": e["reason"]} for e in second["events"]],
    }
    atomic_write(root / REPORT, json.dumps(report, indent=1).encode("utf-8"))
    return report
