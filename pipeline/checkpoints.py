"""CheckpointManager: persistent record of which stages are complete and reusable.

A stage is marked COMPLETED only after its outputs have been published and
verified. On a later run it may be skipped only when its configuration and
every input are unchanged and its saved outputs still verify.
"""
from datetime import datetime, timezone
import json

from .store import atomic_write

CHECKPOINTS = "artifacts/pipeline/checkpoints.json"

COMPLETED, FAILED, RUNNING, WAITING, STALE = "COMPLETED", "FAILED", "RUNNING", "WAITING", "STALE"


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CheckpointManager:
    def __init__(self, root, store, run_id):
        self.path = root / CHECKPOINTS
        self.store = store
        self.data = {"schema_version": 1, "run_id": run_id, "stages": {}}
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if saved.get("run_id") == run_id:
                self.data = saved

    def stage(self, stage_id):
        return self.data["stages"].get(stage_id)

    def status(self, stage_id):
        record = self.stage(stage_id)
        return record["status"] if record else "NOT_RUN"

    def can_skip(self, stage_id, config_fingerprint, input_fingerprints):
        """Return (True, reason) when the saved outputs of a completed stage can be reused."""
        record = self.stage(stage_id)
        if record is None:
            return False, "no checkpoint"
        if record["status"] not in (COMPLETED, STALE):
            return False, f"last status was {record['status']}"
        if record["config_fingerprint"] != config_fingerprint:
            return False, "configuration changed"
        if record["input_fingerprints"] != input_fingerprints:
            changed = sorted(k for k in set(record["input_fingerprints"]) | set(input_fingerprints)
                             if record["input_fingerprints"].get(k) != input_fingerprints.get(k))
            return False, "input changed: " + ", ".join(changed)
        for output in record["outputs"]:
            ok, reason = self.store.verify(output)
            if not ok:
                return False, reason
        return True, "checkpoint valid; outputs verified"

    def restore(self, stage_id):
        """A stale stage whose inputs turned out unchanged is complete again."""
        record = self.stage(stage_id)
        if record and record["status"] == STALE:
            record["status"] = COMPLETED
            record["message"] = record.get("summary") or "Inputs unchanged; saved outputs reused."
            self._save()

    def begin(self, stage_id, config_fingerprint, input_fingerprints):
        previous = self.stage(stage_id) or {}
        self.data["stages"][stage_id] = {
            "status": RUNNING, "started_at": now(), "completed_at": None,
            "config_fingerprint": config_fingerprint, "input_fingerprints": input_fingerprints,
            "outputs": [], "seconds": None, "message": None,
            "executions": previous.get("executions", 0) + 1,
        }
        self._save()

    def complete(self, stage_id, outputs, seconds, summary):
        for output in outputs:
            ok, reason = self.store.verify(output)
            if not ok:
                raise RuntimeError(f"{stage_id} cannot be completed: {reason}")
        record = self.data["stages"][stage_id]
        record.update(status=COMPLETED, completed_at=now(), outputs=outputs, seconds=round(seconds, 3),
                      message=summary, summary=summary)
        self._save()

    def stop(self, stage_id, status, message, seconds=None):
        record = self.data["stages"][stage_id]
        record.update(status=status, message=message, seconds=None if seconds is None else round(seconds, 3))
        self._save()

    def mark_stale(self, stage_ids):
        """Downstream results built from inputs that are now being replaced."""
        changed = False
        for stage_id in stage_ids:
            record = self.stage(stage_id)
            if record and record["status"] == COMPLETED:
                record["status"] = STALE
                record["message"] = "An earlier stage was run again; these outputs are from the previous run."
                changed = True
        if changed:
            self._save()

    def _save(self):
        atomic_write(self.path, json.dumps(self.data, indent=1).encode("utf-8"))
