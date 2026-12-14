"""White-box tests of the Python pipeline.

Each case names the statements, branches or conditions it exercises. Run under
coverage.py to measure statement and branch coverage:

    python -m coverage run --branch --source=pipeline tests/assignment3/wb_python.py
"""
import json
import math
import os
import sys
import time
import warnings

import numpy as np

from a3 import Suite, close, same

from pipeline import checkpoints, common, evaluator, validator
from pipeline.checkpoints import CheckpointManager
from pipeline.controller import PipelineController, StageContext, WaitingForInput, load_config
from pipeline.stages import p01_import, p05_review, p09_calibrate, p11_release
from pipeline.store import ArtifactStore, atomic_write

suite = Suite("whitebox-python")
T = "White-box"
quiet = lambda line: None  # noqa: E731

# ---------------------------------------------------------------- evaluator.py
EV = "pipeline/evaluator.py"


@suite.case(id="WB-P01", type=T, title="softmax(): temperature and numerical stability", feature=EV, requirement="FR-08",
            technique="Statement coverage with boundary values", pre="None.",
            steps="Call softmax on [[2,1,0]] with T = 1, 100 and 0.01, and on [[1000,0,-1000]].",
            input="logits [2,1,0]; T = 1, 100, 0.01; logits [1000,0,-1000]",
            expected="T=1: [0.665241, 0.244728, 0.090031]. T=100: close to uniform. T=0.01: close to [1,0,0]. Large logits give [1,0,0] with no overflow or NaN. Every row sums to 1.",
            target="evaluator.py lines 18-21 (the row maximum is subtracted before exp)")
def _(note):
    one = evaluator.softmax([[2, 1, 0]])[0]
    hot, cold, big = evaluator.softmax([[2, 1, 0]], 100)[0], evaluator.softmax([[2, 1, 0]], 0.01)[0], evaluator.softmax([[1000, 0, -1000]])[0]
    note(f"T=1 {np.round(one, 6).tolist()}; T=100 max {hot.max():.4f}; T=0.01 max {cold.max():.6f}; large logits {big.tolist()}")
    e = [math.exp(2), math.exp(1), 1.0]
    for got, want in zip(one, [x / sum(e) for x in e]):
        close(got, want)
    assert hot.max() < 0.34 and cold.max() > 0.999999 and big.tolist() == [1.0, 0.0, 0.0] and not np.isnan(big).any()
    for row in (one, hot, cold, big):
        close(row.sum(), 1.0)


@suite.case(id="WB-P02", type=T, title="nll(): clip branch for a zero probability", feature=EV, requirement="FR-08",
            technique="Branch coverage (np.clip lower bound)", pre="None.",
            steps="Call nll on logits [[1000,0,0]] with true label 1 (probability underflows to 0), and on [[0,0,0]] with label 0.",
            input="([[1000,0,0]], [1]) and ([[0,0,0]], [0])",
            expected="First: finite (the probability is clipped at 1e-300, so no infinity). Second: ln 3 = 1.098612.",
            target="evaluator.py line 28")
def _(note):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        extreme, uniform = evaluator.nll([[1000, 0, 0]], [1]), evaluator.nll([[0, 0, 0]], [0])
    note(f"extreme {extreme:.3f} (finite {math.isfinite(extreme)}); uniform {uniform:.6f}")
    assert math.isfinite(extreme) and extreme > 600
    close(uniform, math.log(3))


@suite.case(id="WB-P03", type=T, title="per_class(): the three zero-denominator branches", feature=EV, requirement="FR-09",
            technique="Branch / condition coverage", pre="None.",
            steps="Build a confusion matrix in which REFUTE is never predicted and NEI never occurs or is predicted; call per_class.",
            input="true [S,S,R,R], predicted [S,S,S,S]",
            expected="SUPPORT: precision 0.5, recall 1, F1 0.666667. REFUTE: precision 0 (never predicted), recall 0, F1 0. NEI: precision 0, recall 0 (no actual rows), F1 0, support 0. No division error.",
            target="evaluator.py lines 43-45: 'if predicted', 'if actual', 'if precision + recall' (true and false)")
def _(note):
    rows = evaluator.per_class(evaluator.confusion([0, 0, 1, 1], [0, 0, 0, 0]))
    note("; ".join(f"{r['label']} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.6f} n={r['support']}" for r in rows))
    same([rows[0]["precision"], rows[0]["recall"]], [0.5, 1.0])
    close(rows[0]["f1"], 2 / 3)
    same([rows[1]["precision"], rows[1]["recall"], rows[1]["f1"], rows[1]["support"]], [0.0, 0.0, 0.0, 2])
    same([rows[2]["precision"], rows[2]["recall"], rows[2]["f1"], rows[2]["support"]], [0.0, 0.0, 0.0, 0])


@suite.case(id="WB-P04", type=T, title="reliability_bins(): bin edges", feature=EV, requirement="FR-09",
            technique="Boundary value analysis on each bin edge", pre="None.",
            steps="Call reliability_bins with confidences 0.0, 0.1, 0.1000001, 0.5, 0.9, 0.9000001 and 1.0 and 10 bins.",
            input="confidence = [0.0, 0.1, 0.1000001, 0.5, 0.9, 0.9000001, 1.0]",
            expected="Bins are closed on the right: 0.0 and 0.1 fall in bin 1 (0.0 is clipped up), 0.1000001 in bin 2, 0.5 in bin 5, 0.9 in bin 9, 0.9000001 and 1.0 in bin 10. Empty bins report accuracy None.",
            target="evaluator.py line 52 (ceil - 1 and np.clip) and lines 58-59 ('if count' true and false)")
def _(note):
    confidence = np.array([0.0, 0.1, 0.1000001, 0.5, 0.9, 0.9000001, 1.0])
    bins = evaluator.reliability_bins(confidence, np.ones(7), 10)
    counts = [b["count"] for b in bins]
    note(f"counts per bin {counts}; bin 3 accuracy {bins[2]['accuracy']}")
    same(counts, [2, 1, 0, 0, 1, 0, 0, 0, 1, 2])
    same(bins[2]["accuracy"], None)
    same(bins[2]["confidence"], None)


@suite.case(id="WB-P05", type=T, title="expected_calibration_error() and brier_score(): hand-computed values", feature=EV, requirement="FR-09",
            technique="Statement coverage with hand-computed oracle", pre="None.",
            steps="Evaluate 4 pairs whose probabilities are chosen by hand (T = 1).",
            input="probabilities [0.8,0.1,0.1] label S; [0.6,0.3,0.1] label R; [0.2,0.2,0.6] label NEI; [0.3,0.3,0.4] label S",
            expected="Predictions S,S,NEI,NEI; accuracy 0.5. ECE = (1/4)(|1-0.8| + |0.5-0.6|x2 + |0-0.4|) = 0.2. Brier = (0.06 + 0.86 + 0.24 + 0.74)/4 = 0.475.",
            target="evaluator.py lines 64 and 69-71; evaluate() lines 76-99")
def _(note):
    probabilities = np.array([[0.8, 0.1, 0.1], [0.6, 0.3, 0.1], [0.2, 0.2, 0.6], [0.3, 0.3, 0.4]])
    result = evaluator.evaluate(np.log(probabilities), [0, 1, 2, 0])
    note(f"predicted {result['predicted'].tolist()}; accuracy {result['accuracy']}; ECE {result['metrics']['ece']:.6f}; Brier {result['metrics']['brier']:.6f}")
    same(result["predicted"].tolist(), [0, 0, 2, 2])
    same(result["accuracy"], 0.5)
    close(result["metrics"]["ece"], 0.2, 1e-9)
    close(result["metrics"]["brier"], 0.475, 1e-9)


@suite.case(id="WB-P06", type=T, title="brier_score(): range limits", feature=EV, requirement="FR-09",
            technique="Boundary value analysis (0, 2/3, 2)", pre="None.",
            steps="Call brier_score for a perfect, a uniform and a completely wrong prediction.",
            input="[1,0,0] label 0; [1/3,1/3,1/3] label 0; [1,0,0] label 1", expected="0, 0.666667 and 2.",
            target="evaluator.py lines 69-71")
def _(note):
    perfect = evaluator.brier_score(np.array([[1.0, 0, 0]]), np.array([0]))
    uniform = evaluator.brier_score(np.full((1, 3), 1 / 3), np.array([0]))
    wrong = evaluator.brier_score(np.array([[1.0, 0, 0]]), np.array([1]))
    note(f"perfect {perfect}; uniform {uniform:.6f}; wrong {wrong}")
    same(perfect, 0.0)
    close(uniform, 2 / 3)
    same(wrong, 2.0)


@suite.case(id="WB-P07", type=T, title="metric_table(): 16 rows and the calibrated / uncalibrated branch", feature=EV, requirement="FR-09",
            technique="Branch coverage (state == 'calibrated') and loop coverage", pre="None.",
            steps="Call metric_table with two small tests and temperature 2.",
            input="easy and hard tests of 4 pairs each; T = 2",
            expected="16 rows = 2 tests x 2 states x 4 metrics, all keys distinct. Uncalibrated rows equal evaluate(T=1); calibrated rows equal evaluate(T=2); F1 values are equal in both states while ECE differs.",
            target="evaluator.py lines 109-115")
def _(note):
    logits = np.log(np.array([[0.8, 0.1, 0.1], [0.6, 0.3, 0.1], [0.2, 0.2, 0.6], [0.3, 0.3, 0.4]]))
    scores = {"easy": (logits, [0, 1, 2, 0]), "hard": (logits[::-1], [0, 2, 0, 1])}
    rows = evaluator.metric_table("m", scores, 2.0)
    value = lambda t, c, m: next(r["value"] for r in rows if (r["test"], r["calibration"], r["metric"]) == (t, c, m))  # noqa: E731
    note(f"rows {len(rows)}; easy ECE {value('easy', 'uncalibrated', 'ece'):.4f} -> {value('easy', 'calibrated', 'ece'):.4f}; easy macro-F1 {value('easy', 'uncalibrated', 'macro_f1'):.4f} -> {value('easy', 'calibrated', 'macro_f1'):.4f}")
    same(len(rows), 16)
    same(len({(r["test"], r["calibration"], r["metric"]) for r in rows}), 16)
    close(value("easy", "uncalibrated", "ece"), evaluator.evaluate(logits, [0, 1, 2, 0], 1.0)["metrics"]["ece"])
    close(value("easy", "calibrated", "ece"), evaluator.evaluate(logits, [0, 1, 2, 0], 2.0)["metrics"]["ece"])
    same(value("easy", "uncalibrated", "macro_f1"), value("easy", "calibrated", "macro_f1"))
    assert value("easy", "uncalibrated", "ece") != value("easy", "calibrated", "ece")


@suite.case(id="WB-P08", type=T, title="unpack(): labels follow the file's class order", feature=EV, requirement="FR-07",
            technique="Statement coverage", pre="None.",
            steps="Call unpack on a score file whose class_order is [NEI, SUPPORT, REFUTE].",
            input="rows labelled SUPPORT, NEI, REFUTE", expected="Label indices [1, 0, 2]; logits as a 3 x 3 float array.",
            target="evaluator.py lines 121-123")
def _(note):
    logits, labels = evaluator.unpack({"class_order": ["NEI", "SUPPORT", "REFUTE"], "rows": [
        {"logits": [1, 2, 3], "label": "SUPPORT"}, {"logits": [0, 0, 0], "label": "NEI"}, {"logits": [3, 2, 1], "label": "REFUTE"}]})
    note(f"labels {labels.tolist()}; shape {logits.shape}; dtype {logits.dtype}")
    same(labels.tolist(), [1, 0, 2])
    same(logits.shape, (3, 3))


# ------------------------------------------------------------------- common.py
@suite.case(id="WB-P09", type=T, title="auxiliary(): Python features equal the JavaScript features", feature="pipeline/common.py", requirement="FR-06 / FR-07",
            technique="Statement coverage; cross-implementation oracle (same inputs as WB-N01 to WB-N03)", pre="None.",
            steps="Call auxiliary with the inputs used in the JavaScript cases.",
            input='("",""); ("drug does not work","drug helps"); ("dose 5.5 mg and 10 mg daily","patients received 10 mg dose")',
            expected="[0,0,0,0,0,0]; negation flags [1,0,1]; Jaccard 0.5, coverage 0.75, shared numbers 0.5 - identical to backend/inference.mjs.",
            target="common.py lines 60-70 including the max(...,1) guards")
def _(note):
    empty, negated = common.auxiliary("", ""), common.auxiliary("drug does not work", "drug helps")
    numbers = common.auxiliary("dose 5.5 mg and 10 mg daily", "patients received 10 mg dose")
    note(f"empty {empty}; negation flags {negated[2:5]}; numbers case {[numbers[0], numbers[1], numbers[5]]}")
    same(empty, [0, 0, 0.0, 0.0, 0.0, 0.0])
    same(negated[2:5], [1.0, 0.0, 1.0])
    same([numbers[0], numbers[1], numbers[5]], [0.5, 0.75, 0.5])


# -------------------------------------------------------------------- store.py
ST = "pipeline/store.py"


@suite.case(id="WB-P10", type=T, title="ArtifactStore.verify(): all five outcomes", feature=ST, requirement="NFR-02",
            technique="Path coverage (4 failure paths + success)", pre="Empty temporary workspace.",
            steps="Publish a file; verify it; verify an unpublished name; change the recorded schema version; restore it and overwrite the file; delete the file.",
            input="a.json published with {'v': 1}",
            expected='In order: "verified"; "is not in the artifact manifest"; "has schema version 99, expected 1"; "does not match its recorded hash"; "is missing".',
            target="store.py lines 76-86: every return statement")
def _(note):
    root = suite.workspace()
    store = ArtifactStore(root)
    store.begin("PX")
    store.publish_json("out/a.json", {"v": 1})
    seen = [store.verify("out/a.json"), store.verify("out/never.json")]
    store._entries["out/a.json"]["schema_version"] = 99
    seen.append(store.verify("out/a.json"))
    store._entries["out/a.json"]["schema_version"] = 1
    (root / "out/a.json").write_text('{"v":2}', encoding="utf-8")
    seen.append(store.verify("out/a.json"))
    (root / "out/a.json").unlink()
    seen.append(store.verify("out/a.json"))
    note("; ".join(f"{ok}: {reason}" for ok, reason in seen))
    same([ok for ok, _ in seen], [True, False, False, False, False])
    for (_, reason), text in zip(seen, ["verified", "not in the artifact manifest", "schema version 99, expected 1", "does not match its recorded hash", "is missing"]):
        assert text in reason, reason


@suite.case(id="WB-P11", type=T, title="ArtifactStore: publish, manifest reload and fingerprint", feature=ST, requirement="NFR-02",
            technique="Branch coverage", pre="Empty temporary workspace.",
            steps="Publish the same path twice and one text file; open a second store on the same folder; fingerprint an existing and a missing file.",
            input="out/a.json twice, out/b.txt once",
            expected="published() lists each path once; the second store reads the manifest and verifies both files; fingerprint is a 64-character hash, or 'absent' for a missing file; no .tmp file remains.",
            target="store.py lines 33-34 (manifest exists), 58 ('if relative not in'), 72 (is_file true/false), 18-25")
def _(note):
    root = suite.workspace()
    store = ArtifactStore(root)
    store.begin("PX")
    first = store.publish_json("out/a.json", {"v": 1})
    second = store.publish_json("out/a.json", {"v": 2})
    store.publish_text("out/b.txt", "hello")
    again = ArtifactStore(root)
    leftovers = [p.name for p in root.rglob("*.tmp")]
    note(f"published {store.published()}; hash changed {first != second}; reloaded verify {again.verify('out/a.json')[0]}, {again.verify('out/b.txt')[0]}; "
         f"fingerprint length {len(again.fingerprint('out/a.json'))}; missing '{again.fingerprint('out/none')}'; tmp files {leftovers}; stage {again.entry('out/a.json')['stage']}")
    same(store.published(), ["out/a.json", "out/b.txt"])
    assert first != second and again.verify("out/a.json")[0] and again.verify("out/b.txt")[0]
    same(again.fingerprint("out/a.json"), second)
    same(again.fingerprint("out/none"), "absent")
    same(leftovers, [])
    same(again.exists("out/a.json"), True)


# -------------------------------------------------------------- checkpoints.py
CP = "pipeline/checkpoints.py"


def checkpoint_fixture():
    root = suite.workspace()
    store = ArtifactStore(root)
    manager = CheckpointManager(root, store, "run-1")
    store.begin("S1")
    store.publish_json("out/s1.json", {"v": 1})
    manager.begin("S1", "cfg-a", {"in.json": "h1"})
    manager.complete("S1", store.published(), 0.5, "done")
    return root, store, manager


@suite.case(id="WB-P12", type=T, title="CheckpointManager.can_skip(): every decision outcome", feature=CP, requirement="NFR-02",
            technique="Decision / path coverage (6 paths)", pre="One stage S1 completed with configuration cfg-a, input in.json=h1 and one verified output.",
            steps="Call can_skip for: an unknown stage; S1 unchanged; S1 with another configuration; S1 with a changed input hash; S1 with an added input; S1 after its output is overwritten; S1 after its status is set to FAILED.",
            input="7 situations",
            expected='(False, "no checkpoint"); (True, "checkpoint valid; outputs verified"); (False, "configuration changed"); (False, "input changed: in.json"); (False, "input changed: extra.json"); (False, "...does not match its recorded hash"); (False, "last status was FAILED").',
            target="checkpoints.py lines 40-55: every return")
def _(note):
    root, store, manager = checkpoint_fixture()
    seen = [manager.can_skip("S9", "cfg-a", {}), manager.can_skip("S1", "cfg-a", {"in.json": "h1"}), manager.can_skip("S1", "cfg-b", {"in.json": "h1"}),
            manager.can_skip("S1", "cfg-a", {"in.json": "h2"}), manager.can_skip("S1", "cfg-a", {"in.json": "h1", "extra.json": "h3"})]
    (root / "out/s1.json").write_text("tampered", encoding="utf-8")
    seen.append(manager.can_skip("S1", "cfg-a", {"in.json": "h1"}))
    manager.stop("S1", checkpoints.FAILED, "boom", 0.1)
    seen.append(manager.can_skip("S1", "cfg-a", {"in.json": "h1"}))
    note("; ".join(f"{ok}: {reason}" for ok, reason in seen))
    same([ok for ok, _ in seen], [False, True, False, False, False, False, False])
    same([reason for _, reason in seen][:5], ["no checkpoint", "checkpoint valid; outputs verified", "configuration changed", "input changed: in.json", "input changed: extra.json"])
    assert "does not match its recorded hash" in seen[5][1]
    same(seen[6][1], "last status was FAILED")


@suite.case(id="WB-P13", type=T, title="mark_stale() and restore(): status transitions", feature=CP, requirement="NFR-02",
            technique="State transition / branch coverage", pre="S1 COMPLETED; S2 FAILED; S3 has no checkpoint.",
            steps="mark_stale([S1,S2,S3]); can_skip(S1); restore(S1); restore(S2); restore(S3); mark_stale([S2]).",
            input="three stages in different states",
            expected="Only the COMPLETED stage becomes STALE. A STALE stage with unchanged inputs can still be skipped, and restore() returns it to COMPLETED with its summary. FAILED and unknown stages are not touched; mark_stale on them writes nothing.",
            target="checkpoints.py lines 59-63 (if true/false) and 92-100 ('if record and ...', 'if changed')")
def _(note):
    root, store, manager = checkpoint_fixture()
    manager.begin("S2", "cfg", {})
    manager.stop("S2", checkpoints.FAILED, "boom")
    manager.mark_stale(["S1", "S2", "S3"])
    after_mark = [manager.status(s) for s in ("S1", "S2", "S3")]
    skip = manager.can_skip("S1", "cfg-a", {"in.json": "h1"})
    manager.restore("S1")
    manager.restore("S2")
    manager.restore("S3")
    saved_before = manager.path.read_bytes()
    manager.mark_stale(["S2", "S3"])
    note(f"after mark_stale {after_mark}; stale can be skipped {skip[0]}; after restore {[manager.status(s) for s in ('S1', 'S2', 'S3')]}; message '{manager.stage('S1')['message']}'; file rewritten by no-op {saved_before != manager.path.read_bytes()}")
    same(after_mark, ["STALE", "FAILED", "NOT_RUN"])
    same(skip[0], True)
    same([manager.status(s) for s in ("S1", "S2", "S3")], ["COMPLETED", "FAILED", "NOT_RUN"])
    same(manager.stage("S1")["message"], "done")
    same(saved_before, manager.path.read_bytes())


@suite.case(id="WB-P14", type=T, title="complete() refuses an unverifiable output; run_id isolation; execution counter", feature=CP, requirement="NFR-02",
            technique="Branch coverage (exception path; run_id equal / different)", pre="S1 completed under run-1.",
            steps="begin(S2) then complete(S2) naming a file that was never published; begin(S1) again; open the checkpoint file under run-1 and under run-2.",
            input="outputs ['out/ghost.json']; run_id run-1 / run-2",
            expected="complete raises RuntimeError and S2 stays RUNNING (never COMPLETED). The execution counter of S1 becomes 2. The same run_id loads the saved stages; another run_id starts empty.",
            target="checkpoints.py lines 26-29, 71, 76-79")
def _(note):
    root, store, manager = checkpoint_fixture()
    manager.begin("S2", "cfg", {})
    try:
        manager.complete("S2", ["out/ghost.json"], 0.1, "x")
        raised = "no exception"
    except RuntimeError as error:
        raised = f"RuntimeError: {error}"
    manager.begin("S1", "cfg-a", {"in.json": "h1"})
    same_run, other_run = CheckpointManager(root, store, "run-1"), CheckpointManager(root, store, "run-2")
    note(f"{raised}; S2 status {manager.status('S2')}; S1 executions {manager.stage('S1')['executions']}; run-1 sees {sorted(same_run.data['stages'])}; run-2 sees {sorted(other_run.data['stages'])}")
    assert raised.startswith("RuntimeError") and "not in the artifact manifest" in raised
    same(manager.status("S2"), "RUNNING")
    same(manager.stage("S1")["executions"], 2)
    same(sorted(same_run.data["stages"]), ["S1", "S2"])
    same(other_run.data["stages"], {})


# --------------------------------------------------------------- controller.py
CT = "pipeline/controller.py"


class Stub:
    """A stage with the same interface as pipeline/stages/pNN_*.py, used to drive the controller."""
    CONFIG_KEYS = ["seed"]

    def __init__(self, stage_id, depends=(), behaviour="ok"):
        self.ID, self.NAME, self.DEPENDS, self.behaviour, self.calls, self.payload = stage_id, "stub " + stage_id, list(depends), behaviour, 0, 0

    def inputs(self, config):
        return [f"work/{d}.json" for d in self.DEPENDS]

    def run(self, ctx):
        self.calls += 1
        if self.behaviour == "fail":
            raise RuntimeError("boom")
        if self.behaviour == "wait":
            raise WaitingForInput("need two reviews")
        ctx.publish_json(f"work/{self.ID}.json", {"stage": self.ID, "payload": self.payload})
        return f"{self.ID} done"


def controller_with(*stubs):
    controller = PipelineController(suite.workspace())
    controller.stages, controller.order = list(stubs), [s.ID for s in stubs]
    return controller


def events(result):
    return " ".join(f"{e['stage']}:{e['event']}" for e in result["events"])


@suite.case(id="WB-P15", type=T, title="run(): execute path, then skip path", feature=CT, requirement="NFR-02",
            technique="Path coverage (basis path 1 and 2)", pre="Three stub stages A -> B -> C in an empty workspace.",
            steps="run(); run() again.", input="no options",
            expected="First run: A, B and C executed, ok and complete. Second run: all three skipped with reason 'checkpoint valid; outputs verified'; no stage body runs again. Each event is appended to the execution log.",
            target="controller.py lines 112-119 (skip) and 122-146 (execute)")
def _(note):
    a, b, c = Stub("A"), Stub("B", ["A"]), Stub("C", ["B"])
    controller = controller_with(a, b, c)
    first, second = controller.run(echo=quiet), controller.run(echo=quiet)
    log = (controller.root / "artifacts/pipeline/execution-log.jsonl").read_text(encoding="utf-8").splitlines()
    note(f"first [{events(first)}] complete {first['complete']}; second [{events(second)}]; calls {a.calls},{b.calls},{c.calls}; log lines {len(log)}")
    same(first["executed"], ["A", "B", "C"])
    same([first["ok"], first["complete"]], [True, True])
    same(second["skipped"], ["A", "B", "C"])
    same([a.calls, b.calls, c.calls], [1, 1, 1])
    same(len(log), 6)
    same({e["reason"] for e in second["events"]}, {"checkpoint valid; outputs verified"})


@suite.case(id="WB-P16", type=T, title="run(): failure halts every later stage", feature=CT, requirement="NFR-02",
            technique="Path coverage (except Exception; halted flag)", pre="Stages A, B (raises RuntimeError), C depends on B, D has no dependency.",
            steps="run().", input="B fails",
            expected="A executed; B failed with 'RuntimeError: boom'; C blocked 'waiting for B'; D blocked 'waiting for an earlier failure' although it has no dependency. ok = False. B is FAILED, C and D are NOT_RUN.",
            target="controller.py lines 105-109 and 136-142")
def _(note):
    controller = controller_with(Stub("A"), Stub("B", ["A"], "fail"), Stub("C", ["B"]), Stub("D"))
    result = controller.run(echo=quiet)
    reasons = {e["stage"]: e["reason"] for e in result["events"]}
    note(f"[{events(result)}]; B '{reasons['B']}'; C '{reasons['C']}'; D '{reasons['D']}'; ok {result['ok']}; statuses {[controller.checkpoints.status(s) for s in 'ABCD']}")
    same(events(result), "A:executed B:failed C:blocked D:blocked")
    same([reasons["B"], reasons["C"], reasons["D"]], ["RuntimeError: boom", "waiting for B", "waiting for an earlier failure"])
    same(result["ok"], False)
    same([controller.checkpoints.status(s) for s in "ABCD"], ["COMPLETED", "FAILED", "NOT_RUN", "NOT_RUN"])


@suite.case(id="WB-P17", type=T, title="run(): waiting stage blocks only its dependants", feature=CT, requirement="FR-04 / NFR-02",
            technique="Path coverage (except WaitingForInput)", pre="Stages A, B (raises WaitingForInput), C depends on B, D depends on A.",
            steps="run().", input="B waits for input",
            expected="A executed; B waiting; C blocked 'waiting for B'; D still executed because waiting is not a failure. ok = True, complete = False, B is WAITING with its message.",
            target="controller.py lines 131-135")
def _(note):
    controller = controller_with(Stub("A"), Stub("B", ["A"], "wait"), Stub("C", ["B"]), Stub("D", ["A"]))
    result = controller.run(echo=quiet)
    note(f"[{events(result)}]; ok {result['ok']}; complete {result['complete']}; B {controller.checkpoints.status('B')}: '{controller.checkpoints.stage('B')['message']}'")
    same(events(result), "A:executed B:waiting C:blocked D:executed")
    same([result["ok"], result["complete"], result["waiting"]], [True, False, ["B"]])
    same(controller.checkpoints.stage("B")["message"], "need two reviews")


@suite.case(id="WB-P18", type=T, title="run(fail_at): interruption before the checkpoint, then resume", feature=CT, requirement="NFR-02",
            technique="Path coverage (InjectedFailure) - the NFR-02 mechanism in isolation", pre="Stages A -> B -> C.",
            steps="run(fail_at='B'); run().", input="fail_at = B",
            expected="First run: A executed, B failed (its output file exists but its checkpoint is FAILED), C blocked. Second run: A skipped (0 completed stages executed again), B and C executed; B has 2 executions, A has 1.",
            target="controller.py lines 128-129")
def _(note):
    a, b, c = Stub("A"), Stub("B", ["A"]), Stub("C", ["B"])
    controller = controller_with(a, b, c)
    first = controller.run(fail_at="B", echo=quiet)
    file_written, status = (controller.root / "work/B.json").is_file(), controller.checkpoints.status("B")
    second = controller.run(echo=quiet)
    note(f"first [{events(first)}]; B output on disk {file_written}, checkpoint {status}; second [{events(second)}]; executions A {controller.checkpoints.stage('A')['executions']}, B {controller.checkpoints.stage('B')['executions']}")
    same(events(first), "A:executed B:failed C:blocked")
    same([file_written, status], [True, "FAILED"])
    same(events(second), "A:skipped B:executed C:executed")
    same([controller.checkpoints.stage("A")["executions"], controller.checkpoints.stage("B")["executions"]], [1, 2])


@suite.case(id="WB-P19", type=T, title="run(force): forced stage, stale marking and restore", feature=CT, requirement="NFR-02",
            technique="Decision coverage (stage in force; downstream input changed or not)", pre="Stages A -> B -> C completed.",
            steps="run(force=['A']) with A producing the same output; then make A produce a different output and run(force=['A']); run(force='all').",
            input="force = ['A'] (same output), ['A'] (new output), 'all'",
            expected="Same output: A executed with reason 'forced'; B and C are marked STALE, found unchanged, restored to COMPLETED and skipped. New output: B executed because 'input changed: work/A.json'; C skipped because B wrote the same file. force='all': all three executed.",
            target="controller.py lines 99, 112-122; _downstream lines 67-76")
def _(note):
    a, b, c = Stub("A"), Stub("B", ["A"]), Stub("C", ["B"])
    controller = controller_with(a, b, c)
    controller.run(echo=quiet)
    same_output = controller.run(force=["A"], echo=quiet)
    statuses = [controller.checkpoints.status(s) for s in "ABC"]
    a.payload = 1
    new_output = controller.run(force=["A"], echo=quiet)
    reason_b = next(e["reason"] for e in new_output["events"] if e["stage"] == "B")
    everything = controller.run(force="all", echo=quiet)
    note(f"same output [{events(same_output)}] statuses {statuses}; new output [{events(new_output)}] B reason '{reason_b}'; force all [{events(everything)}]; downstream of A {controller._downstream('A')}")
    same(events(same_output), "A:executed B:skipped C:skipped")
    same(statuses, ["COMPLETED", "COMPLETED", "COMPLETED"])
    same(events(new_output), "A:executed B:executed C:skipped")
    assert reason_b.startswith("input changed: work/A.json")
    same(everything["executed"], ["A", "B", "C"])


@suite.case(id="WB-P20", type=T, title="run(until) and invalid stage names", feature=CT, requirement="NFR-02",
            technique="Branch coverage (until given / not in order / loop break)", pre="Stages A -> B -> C, nothing run.",
            steps="run(until='B'); run(until='Z').", input="until = B, Z",
            expected="until=B: A and B executed, C has no event and stays NOT_RUN, complete = False. until=Z: ValueError 'Unknown stage Z' before any stage runs.",
            target="controller.py lines 97-98 and 103-104")
def _(note):
    controller = controller_with(Stub("A"), Stub("B", ["A"]), Stub("C", ["B"]))
    result = controller.run(until="B", echo=quiet)
    try:
        controller.run(until="Z", echo=quiet)
        raised = "no exception"
    except ValueError as error:
        raised = f"ValueError: {error}"
    note(f"[{events(result)}]; C {controller.checkpoints.status('C')}; complete {result['complete']}; {raised}")
    same(events(result), "A:executed B:executed")
    same([controller.checkpoints.status("C"), result["complete"]], ["NOT_RUN", False])
    same(raised, "ValueError: Unknown stage Z")


@suite.case(id="WB-P21", type=T, title="run(): changed configuration, damaged output and deleted output", feature=CT, requirement="NFR-01 / NFR-02",
            technique="Condition coverage of the skip decision inside the controller", pre="Stages A -> B completed.",
            steps="Change config['seed']; run. Overwrite work/B.json; run. Delete work/A.json; run.",
            input="seed 42 -> 43; tampered output; deleted output",
            expected="Changed seed: both stages executed, reason starts 'configuration changed'. Tampered B: A skipped, B executed, reason names the hash mismatch. Deleted A: A executed with reason '... is missing'.",
            target="controller.py lines 110-113 with checkpoints.py lines 45-54")
def _(note):
    controller = controller_with(Stub("A"), Stub("B", ["A"]))
    controller.run(echo=quiet)
    controller.config["seed"] += 1
    seed = controller.run(echo=quiet)
    (controller.root / "work/B.json").write_text("tampered", encoding="utf-8")
    tampered = controller.run(echo=quiet)
    (controller.root / "work/A.json").unlink()
    deleted = controller.run(echo=quiet)
    reason = lambda result, stage: next(e["reason"] for e in result["events"] if e["stage"] == stage)  # noqa: E731
    note(f"seed [{events(seed)}] '{reason(seed, 'A')[:22]}'; tampered [{events(tampered)}] '{reason(tampered, 'B')[:48]}'; deleted [{events(deleted)}] '{reason(deleted, 'A')[:26]}'")
    same(seed["executed"], ["A", "B"])
    assert reason(seed, "A").startswith("configuration changed")
    same(events(tampered), "A:skipped B:executed")
    assert "does not match its recorded hash" in reason(tampered, "B")
    assert deleted["executed"][0] == "A" and "is missing" in reason(deleted, "A")


@suite.case(id="WB-P22", type=T, title="load_config(), real stage graph and status()", feature=CT, requirement="FR-04 / LA03 architecture",
            technique="Branch coverage; structural check of the dependency graph", pre="Real stage list P01 to P11.",
            steps="load_config(None), load_config('provisional-unreviewed'), load_config('skip'); _downstream for P03, P05, P07 and P11; status() in an empty workspace.",
            input="policies None / provisional-unreviewed / skip",
            expected="Default policy two-reviewer; override applied; 'skip' raises ValueError. Downstream of P03 = P04 to P11 (P04 and P07 both read the P03 output); of P05 = P06,P08-P11; of P07 = P08-P11; of P11 = none. status() lists 11 stages, all NOT_RUN.",
            target="controller.py lines 40-46, 67-76 and 158-166")
def _(note):
    default, override = load_config()["review"]["policy"], load_config("provisional-unreviewed")["review"]["policy"]
    try:
        load_config("skip")
        raised = "no exception"
    except ValueError as error:
        raised = "ValueError"
    controller = PipelineController(suite.workspace())
    down = {s: controller._downstream(s) for s in ("P03", "P05", "P07", "P11")}
    rows = controller.status()
    note(f"default {default}; override {override}; invalid -> {raised}; downstream P03 {down['P03']}; P07 {down['P07']}; P11 {down['P11']}; status rows {len(rows)}, statuses {sorted({r['status'] for r in rows})}")
    same([default, override, raised], ["two-reviewer", "provisional-unreviewed", "ValueError"])
    same(down["P03"], ["P04", "P05", "P06", "P07", "P08", "P09", "P10", "P11"])
    same(down["P05"], ["P06", "P08", "P09", "P10", "P11"])
    same(down["P07"], ["P08", "P09", "P10", "P11"])
    same(down["P11"], [])
    same([len(rows), {r["status"] for r in rows}], [11, {"NOT_RUN"}])


# ---------------------------------------------------------------- validator.py
VA = "pipeline/validator.py"


def small_bundle():
    logits = np.log(np.array([[0.8, 0.1, 0.1], [0.6, 0.3, 0.1], [0.2, 0.2, 0.6], [0.3, 0.3, 0.4]])).tolist()
    labels = ["SUPPORT", "REFUTE", "NEI", "SUPPORT"]
    order = ["SUPPORT", "REFUTE", "NEI"]
    scores = {"easy": [{"logits": l, "label": y} for l, y in zip(logits, labels)],
              "hard": [{"logits": l, "label": y} for l, y in zip(logits[::-1], labels)]}
    arrays = {t: (np.array([r["logits"] for r in rows]), np.array([order.index(r["label"]) for r in rows])) for t, rows in scores.items()}
    return {"run_id": "t", "model": "m", "class_order": order, "temperature": 1.3, "tolerance": 1e-6, "provisional": False,
            "metric_settings": {"names": evaluator.METRICS, "ece_bins": 10}, "scores": scores,
            "original_metrics": evaluator.metric_table("m", arrays, 1.3, 10)}


@suite.case(id="WB-P23", type=T, title="replay(): tolerance boundary", feature=VA, requirement="NFR-01",
            technique="Boundary value analysis on the 0.000001 tolerance", pre="A hand-built replay bundle of 2 x 4 pairs whose 16 original values were computed by the Evaluator.",
            steps="Replay unchanged; add 0.0000005 to one original value; add 0.000002 to it.",
            input="difference = 0, 5e-7, 2e-6",
            expected="0 and 5e-7 (inside the tolerance): 16 of 16 pass, passed = True. 2e-6 (outside): 15 of 16, passed = False, and the changed row is the one reported as failing. retrained and temperature_refitted are False.",
            target="validator.py lines 27-34: 'difference <= tolerance' true and false")
def _(note):
    bundle = small_bundle()
    exact = validator.replay(bundle)
    bundle["original_metrics"][5]["value"] += 5e-7
    inside = validator.replay(bundle)
    bundle["original_metrics"][5]["value"] += 1.5e-6
    outside = validator.replay(bundle)
    failing = [i for i, r in enumerate(outside["rows"]) if not r["passed"]]
    note(f"exact {exact['values_passed']}/16 max diff {exact['max_difference']}; +5e-7 {inside['values_passed']}/16 passed {inside['passed']}; +2e-6 {outside['values_passed']}/16 passed {outside['passed']}, failing row index {failing}")
    same([exact["values_passed"], exact["passed"], exact["max_difference"]], [16, True, 0.0])
    same([inside["values_passed"], inside["passed"]], [16, True])
    same([outside["values_passed"], outside["passed"], failing], [15, False, [5]])
    same([exact["retrained"], exact["temperature_refitted"]], [False, False])


@suite.case(id="WB-P24", type=T, title="replay(): missing and unknown original values", feature=VA, requirement="NFR-01",
            technique="Branch coverage (value is None; len(rows) != expected; empty max)", pre="Hand-built bundle as in WB-P23.",
            steps="Remove one original row; rename the metric of one row to 'auroc'; replay a bundle whose only original row is unknown.",
            input="15 originals; 16 originals with one unknown; 1 unknown original",
            expected="15 originals: all 15 pass individually but passed = False because 16 are expected. Unknown metric: reproduced = None, difference = None, that row fails. Only unknown rows: max_difference = None.",
            target="validator.py lines 28-29, 33-34 and 37")
def _(note):
    short = small_bundle()
    short["original_metrics"].pop()
    fewer = validator.replay(short)
    renamed = small_bundle()
    renamed["original_metrics"][0]["metric"] = "auroc"
    unknown = validator.replay(renamed)
    only = small_bundle()
    only["original_metrics"] = [dict(only["original_metrics"][0], metric="auroc")]
    alone = validator.replay(only)
    note(f"15 originals: compared {fewer['compared']}, values passed {fewer['values_passed']}, passed {fewer['passed']}; unknown metric: reproduced {unknown['rows'][0]['reproduced']}, row passed {unknown['rows'][0]['passed']}, overall {unknown['passed']}; only unknown: max_difference {alone['max_difference']}")
    same([fewer["compared"], fewer["values_passed"], fewer["passed"]], [15, 15, False])
    same([unknown["rows"][0]["reproduced"], unknown["rows"][0]["difference"], unknown["rows"][0]["passed"], unknown["passed"]], [None, None, False, False])
    same(alone["max_difference"], None)


# ------------------------------------------------------- stages/p05_review.py
P5 = "pipeline/stages/p05_review.py"


@suite.case(id="WB-P25", type=T, title="latest_reviews(): filtering and 'latest wins'", feature=P5, requirement="FR-04",
            technique="Condition coverage of the three-part filter", pre="Temporary review file.",
            steps="Call latest_reviews for a missing file; then for a file with a valid review, a later review by the same reviewer written with other case and spacing, an unknown candidate, an invalid decision and an empty reviewer name.",
            input="6 records for candidates c1 and c2",
            expected="Missing file -> {}. Result: c1 has one reviewer 'ann lee' whose decision is the later one ('unrelated') and 'bob' = 'insufficient'. The unknown candidate, the invalid decision and the empty name are ignored.",
            target="p05_review.py lines 38-47: each operand of the 'or' condition true once")
def _(note):
    root = suite.workspace()
    path = root / "reviews.json"
    missing = p05_review.latest_reviews(path, {"c1"}, ["insufficient", "sufficient", "unrelated"])
    path.write_text(json.dumps({"reviews": [
        {"candidate_id": "c1", "reviewer": "Ann Lee", "decision": "insufficient"},
        {"candidate_id": "c1", "reviewer": "bob", "decision": "insufficient"},
        {"candidate_id": "c1", "reviewer": "  ann   LEE ", "decision": "unrelated"},
        {"candidate_id": "zz", "reviewer": "bob", "decision": "insufficient"},
        {"candidate_id": "c2", "reviewer": "bob", "decision": "maybe"},
        {"candidate_id": "c2", "reviewer": "   ", "decision": "sufficient"}]}), encoding="utf-8")
    found = p05_review.latest_reviews(path, {"c1", "c2"}, ["insufficient", "sufficient", "unrelated"])
    note(f"missing file {missing}; result {found}")
    same(missing, {})
    same(found, {"c1": {"ann lee": "unrelated", "bob": "insufficient"}})


@suite.case(id="WB-P26", type=T, title="cohen_kappa(): three paths", feature=P5, requirement="FR-04",
            technique="Path coverage with a hand-computed value", pre="None.",
            steps="Call cohen_kappa with no pairs; with pairs on which both reviewers always give the same single answer; with (i,i),(i,u),(u,u),(i,i).",
            input="[]; 3 x (insufficient, insufficient); 4 mixed pairs",
            expected="None; 1.0 (expected agreement is 1, the division is avoided); observed 0.75, expected (3x2 + 1x2)/16 = 0.5, kappa = 0.5.",
            target="p05_review.py lines 51-57")
def _(note):
    categories = ["insufficient", "sufficient", "unrelated"]
    i, u = "insufficient", "unrelated"
    values = [p05_review.cohen_kappa([], categories), p05_review.cohen_kappa([(i, i)] * 3, categories), p05_review.cohen_kappa([(i, i), (i, u), (u, u), (i, i)], categories)]
    note(f"{values}")
    same(values, [None, 1.0, 0.5])


class Published:
    """Minimal stand-in for the stage context: reads the workspace and records what is published."""

    def __init__(self, root, config):
        self.root, self.config, self.published = root, config, {}

    def read(self, relative):
        return json.loads((self.root / relative).read_text(encoding="utf-8"))

    def publish_json(self, relative, value):
        self.published[relative] = value


def review_fixture(policy):
    root = suite.workspace()
    (root / "data/hard").mkdir(parents=True)
    candidates = [{"id": f"c{n}", "claim_id": str(n), "claim_coverage": coverage} for n, coverage in enumerate([0.5, 0.2, 0.1999, 0.0], 1)]
    (root / "data/hard/candidates.json").write_text(json.dumps(candidates), encoding="utf-8")
    return root, Published(root, load_config(policy))


@suite.case(id="WB-P27", type=T, title="P05 run(): provisional branch and its coverage threshold", feature=P5, requirement="FR-04",
            technique="Branch coverage + boundary value analysis (floor 0.2)", pre="Four candidates with claim coverage 0.5, 0.2, 0.1999 and 0.0; policy provisional-unreviewed.",
            steps="Call p05_review.run.", input="coverage = 0.5, 0.2, 0.1999, 0.0",
            expected="0.5 and exactly 0.2 are accepted; 0.1999 and 0.0 are rejected. Output is marked provisional = True with 0 reviewers and no agreement; the summary says 'provisional, not reviewed'. inputs() does not include the review file.",
            target="p05_review.py lines 31-33 and 63-68")
def _(note):
    root, ctx = review_fixture("provisional-unreviewed")
    summary = p05_review.run(ctx)
    out = ctx.published[p05_review.ADJUDICATED]
    note(f"statuses {[d['status'] for d in out['decisions']]}; provisional {out['provisional']}; reviewers {out['reviewers']}; agreement {out['agreement']}; summary '{summary}'; inputs {len(p05_review.inputs(ctx.config))}")
    same([d["status"] for d in out["decisions"]], ["accepted", "accepted", "rejected", "rejected"])
    same([out["provisional"], out["reviewers"], out["agreement"], out["accepted"], out["rejected"]], [True, 0, None, 2, 2])
    assert "provisional, not reviewed" in summary
    same(len(p05_review.inputs(ctx.config)), 1)


@suite.case(id="WB-P28", type=T, title="P05 run(): two-reviewer branch - waiting, acceptance rule and aliases", feature=P5, requirement="FR-04",
            technique="Decision table for the acceptance rule; branch coverage of the waiting check", pre="Four candidates; policy two-reviewer.",
            steps="Run with no review file; run with two reviews for three candidates and one for the fourth; add the last review and run. Decisions: c1 (ins, ins), c2 (ins, suff), c3 (unrel, unrel), c4 (suff, ins).",
            input="reviewers 'Sara Khan' and 'Omar Ali'",
            expected="No file: WaitingForInput '0 of 4'. Incomplete: WaitingForInput '3 of 4'. Complete: only c1 is accepted (both insufficient); agreement 2 of 4 = 0.5; both_insufficient = 1; not provisional; reviewers shown as R1 and R2 and the real names are absent from the output. inputs() includes the review file.",
            target="p05_review.py lines 31-32, 70-93")
def _(note):
    root, ctx = review_fixture("two-reviewer")
    waits = []

    def attempt():
        try:
            return p05_review.run(ctx)
        except WaitingForInput as waiting:
            waits.append(str(waiting)[:6])
            return None

    attempt()
    answers = {"c1": ("insufficient", "insufficient"), "c2": ("insufficient", "sufficient"), "c3": ("unrelated", "unrelated"), "c4": ("sufficient", "insufficient")}
    reviews = [{"candidate_id": c, "reviewer": who, "decision": d} for c, pair in answers.items() for who, d in zip(("Sara Khan", "Omar Ali"), pair)]
    (root / p05_review.REVIEWS).write_text(json.dumps({"reviews": reviews[:-1]}), encoding="utf-8")
    attempt()
    (root / p05_review.REVIEWS).write_text(json.dumps({"reviews": reviews}), encoding="utf-8")
    summary = attempt()
    out = ctx.published[p05_review.ADJUDICATED]
    text = json.dumps(out)
    note(f"waits {waits}; statuses {[d['status'] for d in out['decisions']]}; agreement {out['agreement']['percent_agreement']}; both insufficient {out['agreement']['both_insufficient']}; kappa {out['agreement']['cohen_kappa']:.4f}; "
         f"aliases {sorted({r['reviewer'] for d in out['decisions'] for r in d['reviews']})}; names in output {'Sara' in text or 'Omar' in text}; summary '{summary}'")
    same(waits, ["0 of 4", "3 of 4"])
    same([d["status"] for d in out["decisions"]], ["accepted", "rejected", "rejected", "rejected"])
    same([out["agreement"]["percent_agreement"], out["agreement"]["both_insufficient"], out["provisional"], out["reviewers"]], [0.5, 1, False, 2])
    same(sorted({r["reviewer"] for d in out["decisions"] for r in d["reviews"]}), ["R1", "R2"])
    assert "Sara" not in text and "Omar" not in text
    same(len(p05_review.inputs(ctx.config)), 2)


# ---------------------------------------------------- stages/p09_calibrate.py
P9 = "pipeline/stages/p09_calibrate.py"


def calibration_fixture(rows, dataset="calibration-easy"):
    root = suite.workspace()
    (root / "artifacts/scores").mkdir(parents=True)
    (root / p09_calibrate.SCORES).write_text(json.dumps({"dataset": dataset, "class_order": ["SUPPORT", "REFUTE", "NEI"], "provisional": False, "rows": rows}), encoding="utf-8")
    return Published(root, load_config())


@suite.case(id="WB-P29", type=T, title="P09 run(): the two data-isolation guards", feature=P9, requirement="FR-08",
            technique="Branch coverage (both guard conditions true)", pre="Hand-built score files.",
            steps="Run P09 on a score file named 'hard-test'; run it on a calibration file that contains one 'hard-related' row.",
            input="dataset 'hard-test'; one row with construction 'hard-related'",
            expected="Both raise AssertionError ('may only be fitted on the easy calibration scores' / 'Hard NEI must not be used to fit the temperature'); nothing is published.",
            target="p09_calibrate.py lines 29-32")
def _(note):
    row = {"logits": [1.0, 0.0, 0.0], "label": "SUPPORT", "construction": "easy-unrelated"}
    messages = []
    for ctx in (calibration_fixture([row], "hard-test"), calibration_fixture([row, dict(row, construction="hard-related")])):
        try:
            p09_calibrate.run(ctx)
            messages.append("no exception")
        except AssertionError as error:
            messages.append(str(error))
        same(ctx.published, {})
    note("; ".join(messages))
    assert "only be fitted on the easy calibration" in messages[0] and "Hard NEI must not" in messages[1]


@suite.case(id="WB-P30", type=T, title="P09 run(): fitted temperature against a known optimum and the search bounds", feature=P9, requirement="FR-08",
            technique="Statement coverage with an analytical oracle; boundary values of the search interval [0.05, 20]", pre="Hand-built score files.",
            steps="(a) 300 pairs whose logits are 3 x log(p) with labels in exact proportion p: the best temperature is 3. (b) Every pair confidently correct: the optimum is below the lower bound. (c) Every pair confidently wrong: the optimum is above the upper bound.",
            input="p = [0.6, 0.3, 0.1]; logits x 3",
            expected="(a) T = 3.000 (to 3 decimals) and NLL after <= NLL before. (b) T ends at the lower end of the interval, between 0.05 and 0.06 (the loss is numerically 0 there, so the search stops). (c) T ends at the upper bound 20. T is never outside [0.05, 20].",
            target="p09_calibrate.py lines 35-54")
def _(note):
    p = [0.6, 0.3, 0.1]
    logits = [3 * math.log(x) for x in p]
    rows = [{"logits": logits, "label": label, "construction": "easy-unrelated"} for label, n in zip(["SUPPORT", "REFUTE", "NEI"], [180, 90, 30]) for _ in range(n)]
    ctx = calibration_fixture(rows)
    summary = p09_calibrate.run(ctx)
    known = ctx.published[p09_calibrate.TEMPERATURE]
    right = calibration_fixture([{"logits": [2.0, 0.0, 0.0], "label": "SUPPORT", "construction": "easy-unrelated"}] * 20)
    p09_calibrate.run(right)
    wrong = calibration_fixture([{"logits": [2.0, 0.0, 0.0], "label": "REFUTE", "construction": "easy-unrelated"}] * 20)
    p09_calibrate.run(wrong)
    low, high = right.published[p09_calibrate.TEMPERATURE]["temperature"], wrong.published[p09_calibrate.TEMPERATURE]["temperature"]
    note(f"(a) T {known['temperature']:.6f}, NLL {known['nll_before']:.4f} -> {known['nll_after']:.4f}, pairs {known['pairs']}, '{summary}'; (b) T {low:.4f}; (c) T {high:.4f}")
    close(known["temperature"], 3.0, 1e-3)
    assert known["nll_after"] <= known["nll_before"] and known["pairs"] == 300
    assert 0.05 <= low <= 0.06, f"lower-bound case: expected 0.05 to 0.06, actual {low!r}"
    close(high, 20.0, 1e-2)
    assert high <= 20.0


@suite.case(id="WB-P34", type=T, title="atomic_write(): destination held open by another reader (added with the fix of D-10)", feature="pipeline/store.py", requirement="NFR-02",
            technique="Path coverage of the retry loop (no retry / retry then success / waiting time used up)", added="Round 4",
            pre="Temporary folder. On Windows a file cannot be replaced while another handle has it open; the three paths differ only there.",
            steps="(a) Write a file that nobody has open. (b) Hold the file open in a second thread for 0.4 s and write. (c) Shorten the waiting time to 0.3 s, hold the file open for the whole call and write.",
            input="content 'old' replaced by 'new'; reader holds the file for 0 s, 0.4 s and permanently",
            expected="(a) Written at once. (b) Written after the reader has closed the file, without an error. (c) PermissionError after about 0.3 s; the file still holds the old content; no .tmp file is left.",
            target="store.py atomic_write(): os.replace succeeds / PermissionError before the deadline / PermissionError at the deadline")
def _(note):
    import threading
    from pipeline import store as store_module
    folder = suite.workspace()
    path = folder / "checkpoints.json"
    started = time.perf_counter()
    store_module.atomic_write(path, b"old")
    first = time.perf_counter() - started
    opened = threading.Event()

    def hold():
        with open(path, "rb"):
            opened.set()
            time.sleep(0.4)
    reader = threading.Thread(target=hold)
    reader.start()
    opened.wait()
    started = time.perf_counter()
    store_module.atomic_write(path, b"new")
    second = time.perf_counter() - started
    reader.join()
    after_b = path.read_bytes()
    normal_wait, store_module.REPLACE_WAIT_SECONDS = store_module.REPLACE_WAIT_SECONDS, 0.3
    outcome, started = "no error", time.perf_counter()
    try:
        with open(path, "rb"):
            try:
                store_module.atomic_write(path, b"never")
            except PermissionError:
                outcome = "PermissionError"
    finally:
        store_module.REPLACE_WAIT_SECONDS = normal_wait
    third = time.perf_counter() - started
    left = [p.name for p in folder.iterdir()]
    note(f"(a) {first * 1000:.0f} ms; (b) written after {second:.2f} s, content {after_b!r}; (c) {outcome} after {third:.2f} s, content {path.read_bytes()!r}, files {left}; normal waiting time {normal_wait} s")
    same(after_b, b"new")
    if os.name == "nt":
        assert 0.3 <= second < 2 and outcome == "PermissionError" and 0.25 <= third < 1.5
        same([path.read_bytes(), left], [b"new", ["checkpoints.json"]])
    assert first < 0.3


# ------------------------------------------------------- stages/p01_import.py
P1 = "pipeline/stages/p01_import.py"


def import_fixture(claims, documents=((1, "Doc one", ["s0", "s1"]), (2, "Doc two", ["t0"])), skip=()):
    root = suite.workspace()
    raw = root / "data/raw"
    raw.mkdir(parents=True)
    files = {"corpus.jsonl": [{"doc_id": d, "title": t, "abstract": a} for d, t, a in documents], "claims_train.jsonl": claims, "claims_dev.jsonl": []}
    for name, rows in files.items():
        if name not in skip:
            (raw / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    config = load_config()
    config["dataset"].pop("sha256", None)  # hand-made files: no pinned release hashes apply
    return Published(root, config)


@suite.case(id="WB-P32", type=T, title="P01 run(): label mapping, skipped evidence and the three input guards", feature=P1, requirement="FR-01",
            technique="Branch coverage with hand-made SciFact files", pre="Temporary workspace with a 2-document corpus and hand-written claims.",
            steps="(a) Import claims with a SUPPORT rationale, a CONTRADICT rationale and a document with an empty rationale list. (b) Remove a claim file. (c) Use the same claim ID twice. (d) Cite a document that is not in the corpus.",
            input="4 small data sets",
            expected="(a) CONTRADICT becomes REFUTE; SUPPORT stays; the empty rationale adds no evidence; evidence text is built from the cited sentences; IDs are strings. (b) FileNotFoundError naming the file. (c) ValueError 'Duplicate claim IDs'. (d) ValueError naming the claim and the missing document.",
            target="p01_import.py lines 22-24, 32-33, 40, 56-61")
def _(note):
    claims = [{"id": 7, "claim": "c seven", "cited_doc_ids": [1], "evidence": {"1": [{"label": "SUPPORT", "sentences": [0, 1]}]}},
              {"id": 8, "claim": "c eight", "cited_doc_ids": [2, 1], "evidence": {"2": [{"label": "CONTRADICT", "sentences": [0]}], "1": []}},
              {"id": 9, "claim": "c nine", "cited_doc_ids": [2], "evidence": {}}]
    ctx = import_fixture(claims)
    summary = p01_import.run(ctx)
    records, report = ctx.published[p01_import.CLAIMS], ctx.published[p01_import.REPORT]
    labels = [[e["label"] for e in r["evidence"]] for r in records]
    outcomes = []
    for name, fixture in (("missing file", lambda: import_fixture(claims, skip=("claims_dev.jsonl",))),
                          ("duplicate ID", lambda: import_fixture(claims + [claims[0]])),
                          ("unknown document", lambda: import_fixture([dict(claims[2], cited_doc_ids=[99])]))):
        bad = fixture()
        try:
            p01_import.run(bad)
            outcomes.append(f"{name}: no exception")
        except (FileNotFoundError, ValueError) as error:
            outcomes.append(f"{name}: {type(error).__name__} '{str(error)[:62]}'")
        same(bad.published, {})
    note(f"'{summary}'; labels {labels}; text '{records[0]['evidence'][0]['text']}'; claim_id type {type(records[0]['claim_id']).__name__}; without evidence {report['claims_without_evidence']}; " + "; ".join(outcomes))
    same(labels, [["SUPPORT"], ["REFUTE"], []])
    same([records[0]["evidence"][0]["text"], records[0]["claim_id"], report["claims_without_evidence"], report["annotated_pairs"]], ["s0 s1", "7", 1, {"SUPPORT": 1, "REFUTE": 1}])
    assert "FileNotFoundError" in outcomes[0] and "claims_dev.jsonl" in outcomes[0]
    assert "ValueError 'Duplicate claim IDs" in outcomes[1] and "ValueError 'Claim 9 refers to documents missing" in outcomes[2]


@suite.case(id="WB-P33", type=T, title="P01 run(): pinned-release check added with the fix of D-06", feature=P1, requirement="FR-01 / NFR-01",
            technique="Branch coverage (file pinned and equal / pinned and different / not pinned)", pre="Hand-made data set as in WB-P32.", added="Round 2",
            steps="(a) Pin the real hashes of the three hand-made files; import. (b) Append one space to the corpus; import. (c) Remove the pin of the corpus only; import the changed corpus.",
            input="dataset.sha256 = correct hashes; corpus changed by one byte; corpus not pinned",
            expected="(a) Import succeeds. (b) ValueError that names corpus.jsonl only and tells the user to download the files again; nothing is published. (c) Import succeeds because an unpinned file is not checked.",
            target="p01_import.py: 'if name in pinned and sha256_file(...) != pinned[name]' and 'if different'")
def _(note):
    claims = [{"id": 7, "claim": "c seven", "cited_doc_ids": [1], "evidence": {"1": [{"label": "SUPPORT", "sentences": [0]}]}}]
    ctx = import_fixture(claims)
    raw = ctx.root / "data/raw"
    ctx.config["dataset"]["sha256"] = {p.name: common.sha256_file(p) for p in raw.iterdir()}
    first = p01_import.run(ctx)
    with open(raw / "corpus.jsonl", "a", encoding="utf-8") as handle:
        handle.write(" ")
    changed = Published(ctx.root, ctx.config)
    try:
        p01_import.run(changed)
        message = "no exception"
    except ValueError as error:
        message = str(error)
    del ctx.config["dataset"]["sha256"]["corpus.jsonl"]
    unpinned = Published(ctx.root, ctx.config)
    third = p01_import.run(unpinned)
    note(f"(a) '{first}'; (b) ValueError '{message[:74]}...', published {len(changed.published)}; (c) '{third}'")
    assert first.startswith("1 claims") and third.startswith("1 claims")
    assert "corpus.jsonl" in message and "claims_train.jsonl" not in message and "download_data.py" in message
    same(changed.published, {})


# ------------------------------------------------------ stages/p11_release.py
@suite.case(id="WB-P31", type=T, title="P11 scan(): every pattern, the forbidden-name branch and the public-address branch", feature="pipeline/stages/p11_release.py", requirement="NFR-04",
            technique="Condition coverage (each pattern true once; clean file; .joblib skipped; public e-mail)", pre="None.",
            steps="Scan a set of in-memory files: a clean file, one file per pattern, a file named reviews.json, a .joblib file containing a key, and a file with an address listed as public.",
            input="9 files",
            expected="One finding each for: private key, access key, credential assignment, e-mail address, personal folder path, and the forbidden file name. The clean file and the .joblib file give no finding. The public address is listed separately and is not a finding.",
            target="p11_release.py lines 51-67")
def _(note):
    files = {
        "clean.json": b'{"metric": "ece", "value": 0.04}',
        "key.txt": b"-----BEGIN RSA PRIVATE KEY-----",
        "token.txt": b"token ghp_" + b"a" * 36,
        "cred.txt": b'password = "hunter2secret"',
        "mail.txt": b"contact someone.private@example.org",
        "path.txt": b"C:\\Users\\Someone\\data",
        "data/hard/reviews.json": b"{}",
        "model.joblib": b"-----BEGIN RSA PRIVATE KEY-----",
        "abstract.json": b"correspondence: author@university.edu",
    }
    findings, public = p11_release.scan(files, frozenset({"author@university.edu"}))
    by_file = {f["file"]: f["problem"] for f in findings}
    note(f"findings {by_file}; public addresses {[p['file'] for p in public]}")
    same(by_file, {"key.txt": "private key", "token.txt": "access key", "cred.txt": "credential assignment", "mail.txt": "email address",
                   "path.txt": "personal folder path", "data/hard/reviews.json": "file is not permitted in the package"})
    same([p["file"] for p in public], ["abstract.json"])


sys.exit(suite.finish())
