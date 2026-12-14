"""PipelineController: schedules stages P01 to P11 and resumes interrupted runs."""
from datetime import datetime, timezone
import copy
import json
import time
import uuid

from .checkpoints import COMPLETED, FAILED, WAITING, CheckpointManager
from .common import PACKAGE_DIR, read_json, sha256_json, workspace_root
from .store import ArtifactStore, atomic_write

RUN_CONFIG = "artifacts/pipeline/run-config.json"
EXECUTION_LOG = "artifacts/pipeline/execution-log.jsonl"
REVIEW_POLICIES = ("two-reviewer", "provisional-unreviewed")


class WaitingForInput(Exception):
    """A stage cannot finish until a person supplies something (the hard-NEI reviews)."""


class InjectedFailure(RuntimeError):
    """Deliberate interruption used by the recovery test."""


class StageContext:
    """What a stage is allowed to touch: the configuration, the workspace and the store."""

    def __init__(self, root, config, store):
        self.root = root
        self.config = config
        self.store = store

    def read(self, relative):
        return read_json(self.root / relative)

    def publish_json(self, relative, value):
        return self.store.publish_json(relative, value)


def load_config(review_policy=None):
    config = read_json(PACKAGE_DIR / "config.json")
    if review_policy:
        if review_policy not in REVIEW_POLICIES:
            raise ValueError(f"Unknown review policy {review_policy!r}. Use one of: {', '.join(REVIEW_POLICIES)}")
        config["review"]["policy"] = review_policy
    return config


class PipelineController:
    def __init__(self, root=None, review_policy=None):
        from .stages import STAGES
        self.stages = STAGES
        self.order = [stage.ID for stage in STAGES]
        self.root = root or workspace_root()
        self.config = load_config(review_policy)
        self.store = ArtifactStore(self.root)
        self.checkpoints = CheckpointManager(self.root, self.store, self.config["run_id"])
        self.invocation = uuid.uuid4().hex[:12]

    # -- helpers -----------------------------------------------------------
    def _config_fingerprint(self, stage):
        return sha256_json({key: self.config[key] for key in stage.CONFIG_KEYS})

    def _input_fingerprints(self, stage):
        return {relative: self.store.fingerprint(relative) for relative in stage.inputs(self.config)}

    def _downstream(self, stage_id):
        found, changed = {stage_id}, True
        while changed:
            changed = False
            for stage in self.stages:
                if stage.ID not in found and found & set(stage.DEPENDS):
                    found.add(stage.ID)
                    changed = True
        found.discard(stage_id)
        return [s for s in self.order if s in found]

    def _log(self, stage_id, event, reason, seconds=None):
        entry = {"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "run_id": self.config["run_id"],
                 "invocation": self.invocation, "stage": stage_id, "event": event, "reason": reason}
        if seconds is not None:
            entry["seconds"] = round(seconds, 3)
        path = self.root / EXECUTION_LOG
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
        return entry

    # -- public ------------------------------------------------------------
    def run(self, until=None, force=(), fail_at=None, echo=print):
        """Run every stage that is not already complete and valid.

        until   -- last stage to consider, for example "P07"
        force   -- stage IDs to execute even when their checkpoint is valid, or "all"
        fail_at -- stage to interrupt before its checkpoint is committed (recovery test)
        """
        if until and until not in self.order:
            raise ValueError(f"Unknown stage {until}")
        force = set(self.order) if force == "all" else set(force)
        atomic_write(self.root / RUN_CONFIG, json.dumps(self.config, indent=1).encode("utf-8"))
        events, ready, halted = [], set(), False
        for stage in self.stages:
            if until and self.order.index(stage.ID) > self.order.index(until):
                break
            if halted or not set(stage.DEPENDS) <= ready:
                missing = ", ".join(d for d in stage.DEPENDS if d not in ready) or "an earlier failure"
                events.append(self._log(stage.ID, "blocked", f"waiting for {missing}"))
                echo(f"{stage.ID}  blocked   waiting for {missing}")
                continue
            config_fingerprint = self._config_fingerprint(stage)
            input_fingerprints = self._input_fingerprints(stage)
            if stage.ID not in force:
                reusable, reason = self.checkpoints.can_skip(stage.ID, config_fingerprint, input_fingerprints)
                if reusable:
                    self.checkpoints.restore(stage.ID)
                    ready.add(stage.ID)
                    events.append(self._log(stage.ID, "skipped", reason))
                    echo(f"{stage.ID}  skipped   {reason}")
                    continue
            else:
                reason = "forced"
            self.checkpoints.mark_stale(self._downstream(stage.ID))
            self.checkpoints.begin(stage.ID, config_fingerprint, input_fingerprints)
            self.store.begin(stage.ID)
            started = time.perf_counter()
            try:
                summary = stage.run(StageContext(self.root, copy.deepcopy(self.config), self.store))
                if fail_at == stage.ID:
                    raise InjectedFailure(f"{stage.ID} was interrupted before its checkpoint was committed")
                self.checkpoints.complete(stage.ID, self.store.published(), time.perf_counter() - started, summary)
            except WaitingForInput as waiting:
                self.checkpoints.stop(stage.ID, WAITING, str(waiting), time.perf_counter() - started)
                events.append(self._log(stage.ID, "waiting", str(waiting)))
                echo(f"{stage.ID}  waiting   {waiting}")
                continue
            except Exception as error:  # the stage is unfinished; later stages must not run
                message = f"{type(error).__name__}: {error}"
                self.checkpoints.stop(stage.ID, FAILED, message, time.perf_counter() - started)
                events.append(self._log(stage.ID, "failed", message))
                echo(f"{stage.ID}  failed    {message}")
                halted = True
                continue
            seconds = time.perf_counter() - started
            ready.add(stage.ID)
            events.append(self._log(stage.ID, "executed", f"{reason}; {summary}", seconds))
            echo(f"{stage.ID}  executed  {seconds:6.2f}s  {summary}")
        return {
            "invocation": self.invocation,
            "ok": not any(e["event"] == "failed" for e in events),
            "complete": all(self.checkpoints.status(s) == COMPLETED for s in self.order),
            "events": events,
            "executed": [e["stage"] for e in events if e["event"] == "executed"],
            "skipped": [e["stage"] for e in events if e["event"] == "skipped"],
            "failed": [e["stage"] for e in events if e["event"] == "failed"],
            "waiting": [e["stage"] for e in events if e["event"] == "waiting"],
        }

    def status(self):
        rows = []
        for stage in self.stages:
            record = self.checkpoints.stage(stage.ID) or {}
            rows.append({"id": stage.ID, "name": stage.NAME, "depends": stage.DEPENDS,
                         "status": record.get("status", "NOT_RUN"), "completed_at": record.get("completed_at"),
                         "seconds": record.get("seconds"), "message": record.get("message"),
                         "outputs": record.get("outputs", []), "executions": record.get("executions", 0)})
        return rows
