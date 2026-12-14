"""Regression tests.

Recent changes to the project and what each could have broken:

  C1  The single training script (ml/train.py) was split into pipeline stages P01-P03 and P07.
      Risk: prepared data, splits or the trained model change.
  C2  The backend was rewritten for the completed system (temperature, new routes, training routes removed).
      Risk: the original routes, the JavaScript inference or stored history stop working.
  C3  The release ZIP script was changed to leave out the old progress report.
      Risk: wanted files are dropped or private files are included.
  C4  Defect fixes made during this assignment (see the report).
      Risk: any existing behaviour; covered by rerunning every suite after the fixes.

Baselines recorded BEFORE the changes are kept in tests/assignment3/regression-baseline/.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile

from a3 import PROJECT, Suite, same

suite = Suite("regression")
T = "Regression"
BASE = PROJECT / "tests/assignment3/regression-baseline"
NPM = "npm.cmd" if os.name == "nt" else "npm"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recorded_hashes():
    rows = {}
    for line in (BASE / "hashes-before-refactor.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(" *")
        rows[name.strip()] = digest
    return rows


@suite.case(id="RG-01", type=T, title="Existing automated suite still passes", feature="Whole system", requirement="All",
            technique="Retest-all of the existing suite", pre="Project in its current state.", change="C1-C4",
            steps="Run: npm test (20 Node.js tests and 23 Python tests written before this assignment).", input="npm test",
            expected="Exit code 0; Node: 20 passed, 0 failed; Python: 'Ran 23 tests ... OK'.")
def _(note):
    started = time.perf_counter()
    done = subprocess.run([NPM, "test"], cwd=PROJECT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = done.stdout + done.stderr
    counts = {k: int(v) for k, v in re.findall(r"^[#ℹ] (tests|pass|fail) (\d+)", out, re.M)}
    ran = re.search(r"Ran (\d+) tests", out)
    note(f"exit {done.returncode}; Node tests {counts.get('tests')}, pass {counts.get('pass')}, fail {counts.get('fail')}; Python ran {ran.group(1) if ran else '?'}, OK {bool(re.search(r'^OK', out, re.M))}; {time.perf_counter() - started:.0f} s")
    same([done.returncode, counts.get("tests"), counts.get("pass"), counts.get("fail"), ran and ran.group(1), bool(re.search(r"^OK", out, re.M))], [0, 20, 20, 0, "23", True])


@suite.case(id="RG-02", type=T, title="Prepared data and model are byte-identical to the pre-refactor baseline", feature="P01-P03, P07 / M01-M03", requirement="FR-01, FR-02, FR-03, FR-06",
            technique="Baseline comparison (SHA-256)", change="C1",
            pre="hashes-before-refactor.sha256 holds the hashes of 8 files produced by the old single script before it was split into stages.",
            steps="Compute SHA-256 of the 8 project files and compare with the recorded baseline.", input="pairs.json, split-manifest.json, 4 split files, model.json, validation-predictions.json",
            expected="8 of 8 hashes are equal: the refactor changed no prepared pair, split or model weight.")
def _(note):
    recorded = recorded_hashes()
    equal = [name for name, digest in recorded.items() if sha(PROJECT / name) == digest]
    note(f"files compared {len(recorded)}; identical {len(equal)}; different {sorted(set(recorded) - set(equal))}")
    same(len(equal), 8)


@suite.case(id="RG-03", type=T, title="A fresh run from raw data reproduces the baseline", feature="P01-P03, P07 / M01-M03", requirement="FR-01, FR-02, FR-03, FR-06, NFR-01",
            technique="Baseline comparison after re-execution", change="C1, C4",
            pre="Empty workspace containing only data/raw.", steps="Run: python -m pipeline run --until P07 in the empty workspace; hash the same 8 files.",
            input="run --until P07", expected="Exit 0; P01 to P04 and P07 are executed; P05 waits for the review and P06 is blocked (P07 does not depend on them); 8 of 8 hashes equal the pre-refactor baseline.")
def _(note):
    root = suite.workspace("data/raw")
    done = subprocess.run([sys.executable, "-m", "pipeline", "run", "--until", "P07"], cwd=PROJECT, env=dict(os.environ, NEI_ROOT=str(root), PYTHONIOENCODING="utf-8"),
                          capture_output=True, text=True, encoding="utf-8")
    recorded = recorded_hashes()
    equal = [name for name, digest in recorded.items() if (root / name).is_file() and sha(root / name) == digest]
    lines = done.stdout.splitlines()
    note(f"exit {done.returncode}; executed {sum('  executed' in l for l in lines)} (P01-P04, P07); P05 waiting {any(l.startswith('P05  waiting') for l in lines)}; P06 blocked {any(l.startswith('P06  blocked') for l in lines)}; identical to baseline {len(equal)} of {len(recorded)}")
    same([done.returncode, len(equal)], [0, 8])


# ---- The 40% version's own tests, run unchanged against the current code -------------------------
LEGACY = BASE / "legacy-40-percent-tests"
legacy_run = subprocess.run(["node", "--test", "--test-reporter=tap", str(LEGACY / "api.legacy.mjs"), str(LEGACY / "model.legacy.mjs")], cwd=PROJECT,
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
legacy_out = legacy_run.stdout
(PROJECT / "tests/assignment3/evidence/logs").mkdir(parents=True, exist_ok=True)


def legacy_result(name):
    """(passed, expected, actual) of one legacy check, read from the TAP output."""
    match = re.search(r"^\s*(not ok|ok) \d+ - " + re.escape(name) + r".*?(?=^\s*(?:not ok|ok) \d+ - |\Z)", legacy_out, re.M | re.S)
    assert match, f"legacy check not found in the output: {name}"
    block = match.group(0)
    expected, actual = re.search(r"expected: (.+)", block), re.search(r"actual: (.+)", block)
    return match.group(1) == "ok", expected.group(1).strip() if expected else None, actual.group(1).strip() if actual else None


KEEP = [
    ("Loads the live frontend and security headers", "Frontend / service"),
    ("Paginates and filters actual dataset records", "Dataset explorer / M01"),
    ("Rejects invalid input, invalid JSON and cross-origin training requests", "Verify a claim / M04"),
    ("Provides grouped manifest and explicit not-found errors", "Data splits / M02"),
    ("Portable Node inference matches Python probabilities for every saved validation pair", "Inference / M03-M04"),
    ("Every claim and citation-connected group occurs in exactly one split", "Data splits / M02"),
    ("Easy NEI excludes all known evidence and cited papers; IDs and labels are preserved", "Easy NEI / M02"),
    ("Portable inference handles unseen words and Unicode without invalid probabilities", "Inference / M04"),
]
OBSOLETE = [
    ("Reports a real trained model and honest 40% scope", "Overview", "40", "100", "completion is now 100% (10 of 10 modules)"),
    ("Infers, persists history and exports actual probability scores", "Verify a claim / M04", "false", "true", "predictions are now calibrated with the fitted temperature (M07)"),
    ("Final-test/calibration data remain unscored and all probabilities are valid", "Score export / M04", "false", None, "the final tests are now scored by P08, so the 'unscored' flag no longer exists"),
    ("40% scope is exactly four implemented modules out of ten", "Overview", "4", "10", "all ten modules are implemented"),
]
number = 4
for name, feature in KEEP:
    @suite.case(id=f"RG-{number:02d}", type=T, title=f"Legacy check still passes: {name[:58]}", feature=feature, requirement="40% baseline behaviour",
                technique="Rerun of the previous version's test", change="C1, C2",
                pre="Test file from the 40% delivery, unchanged except for its import paths.", steps="Run the legacy test file with node --test and read this check's result.",
                input=f'legacy check "{name}"', expected="ok - the behaviour delivered at 40% is unchanged.")
    def _(note, name=name):
        passed, expected, actual = legacy_result(name)
        note("ok" if passed else f"not ok (expected {expected}, actual {actual})")
        assert passed, "behaviour that existed at 40% has changed"
    number += 1
for name, feature, was, now, why in OBSOLETE:
    @suite.case(id=f"RG-{number:02d}", type=T, title=f"Legacy check made obsolete on purpose: {name[:44]}", feature=feature, requirement="40% scope statement (superseded)",
                technique="Rerun of the previous version's test; classification of the failure", change="C2",
                pre="Test file from the 40% delivery. This check asserts the 40% scope itself.", steps="Run the legacy test file and read this check's result and its failing assertion.",
                input=f'legacy check "{name}"',
                expected=f"not ok, and only because of the intended change: the old test expects {was}" + (f" and the system now gives {now}" if now else "") + f" ({why}). Any other failure would be a regression.")
    def _(note, name=name, was=was, now=now):
        passed, expected, actual = legacy_result(name)
        note(f"{'ok' if passed else 'not ok'}; failing assertion expected {expected}, actual {actual}")
        assert not passed and expected == was and (now is None or actual == now), "the legacy check failed for a different reason than the intended change"
    number += 1

# ---- Backend routes and stored data ---------------------------------------------------------------
state = suite.workspace()
old_history = state / "history-40-percent-format.json"
old_history.write_text(json.dumps([{"id": "11111111-1111-4111-8111-111111111111", "created_at": "2026-12-01T10:00:00.000Z",
                                    "claim": "A claim stored by the 40% version.", "evidence": "Evidence text stored by the 40% version of the workbench.",
                                    "label": "NEI", "confidence": 0.7, "probabilities": {"SUPPORT": 0.2, "REFUTE": 0.1, "NEI": 0.7},
                                    "model": "TF-IDF + Logistic Regression"}]), encoding="utf-8")
PORT = 4295
server = subprocess.Popen(["node", "backend/server.mjs"], cwd=PROJECT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          env=dict(os.environ, PORT=str(PORT), NEI_HISTORY_PATH=str(old_history), NEI_REVIEWS_PATH=str(state / "reviews.json")))


def http(route, method="GET", body=None):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{route}", method=method, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"} if body is not None else {})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8")


for _ in range(100):
    try:
        if http("/api/health")[0] == 200:
            break
    except OSError:
        time.sleep(0.1)

try:
    @suite.case(id=f"RG-{number:02d}", type=T, title="The nine routes of the 40% version still answer", feature="HTTP API", requirement="FR-01, FR-02, FR-07",
                technique="Selective regression (changed component)", change="C2", pre="Current server running on the project data.",
                steps="Call health, summary, modules, dataset, examples, manifest, history, history/export (GET) and predict (POST).", input="9 requests",
                expected="HTTP 200 for all nine.")
    def _(note):
        codes = {route: http(route)[0] for route in ("/api/health", "/api/summary", "/api/modules", "/api/dataset", "/api/examples", "/api/manifest", "/api/history", "/api/history/export")}
        codes["/api/predict"] = http("/api/predict", "POST", {"claim": "Aspirin reduces the risk of heart attack.", "evidence": "A trial found that aspirin lowered the rate of myocardial infarction."})[0]
        note("; ".join(f"{route} {code}" for route, code in codes.items()))
        same(set(codes.values()), {200})
    number += 1

    @suite.case(id=f"RG-{number:02d}", type=T, title="Removed training routes stay removed", feature="HTTP API / Model training page", requirement="Change request: remove the Train button",
                technique="Selective regression (removed feature)", change="C2", pre="Current server.",
                steps="POST /api/training and GET /api/training/status (the routes behind the removed Train button).", input="2 requests",
                expected="HTTP 404 for both: training can no longer be started from the browser; it is run with the pipeline command.")
    def _(note):
        post, get = http("/api/training", "POST", {})[0], http("/api/training/status")[0]
        note(f"POST /api/training {post}; GET /api/training/status {get}")
        same([post, get], [404, 404])
    number += 1

    @suite.case(id=f"RG-{number:02d}", type=T, title="History saved by the 40% version is still readable and exportable", feature="Prediction history / M04", requirement="FR-07",
                technique="Backward-compatibility check with old stored data", change="C2",
                pre="The history file contains one record in the 40% format (no 'calibrated' or 'temperature' field); one new prediction was added by the previous case.",
                steps="GET /api/history; GET /api/history/export.", input="old-format record",
                expected="Both records are listed, the new one first. The export has a header and 2 rows; the old row shows calibrated = false and an empty temperature; no server error.")
    def _(note):
        items = json.loads(http("/api/history")[1])["items"]
        status, text = http("/api/history/export")
        rows = text.split("\r\n")
        old = next(row for row in rows if "11111111-1111" in row)
        note(f"history items {len(items)}; oldest id {items[-1]['id'][:13]}; export HTTP {status}, rows {len(rows) - 1}; old row ends '{old[-52:]}'")
        same([len(items), items[-1]["id"][:8], status, len(rows) - 1], [2, "11111111", 200, 2])
        assert '"false","","TF-IDF + Logistic Regression"' in old
    number += 1

    @suite.case(id=f"RG-{number:02d}", type=T, title="Summary fields used by the original overview page", feature="Overview", requirement="FR-06",
                technique="Selective regression (changed data file)", change="C1, C2",
                pre="Three status flags were removed from training-summary.json during the refactor and are now computed by the server.",
                steps="GET /api/summary and read the fields the overview page used at 40%.", input="none",
                expected="final_test_scored and calibration_fitted are booleans; validation accuracy 0.8159, Macro-F1 0.6693 and NEI-F1 0.9226 are unchanged (4 decimals).")
    def _(note):
        summary = json.loads(http("/api/summary")[1])
        text = json.dumps(summary)
        found = [value in text for value in ("0.8158", "0.6693", "0.9226")]
        note(f"final_test_scored {summary['final_test_scored']!r}; calibration_fitted {summary['calibration_fitted']!r}; hard_nei_reviewed {summary['hard_nei_reviewed']!r}; accuracy 0.8158... present {found[0]}; Macro-F1 0.6693 present {found[1]}; NEI-F1 0.9226 present {found[2]}")
        assert isinstance(summary["final_test_scored"], bool) and isinstance(summary["calibration_fitted"], bool) and all(found)
    number += 1
finally:
    server.terminate()
    server.wait(timeout=10)


@suite.case(id=f"RG-{number:02d}", type=T, title="Build script still produces the static report and dist folder", feature="scripts/build.mjs", requirement="NFR-05",
            technique="Selective regression (rewritten script)", change="C2", pre="Project in its current state.", steps="Run: npm run build", input="npm run build",
            expected="Exit code 0; IMPLEMENTATION_REPORT.html and dist/ exist; dist does not contain the workbench history or the review file.")
def _(note):
    done = subprocess.run([NPM, "run", "build"], cwd=PROJECT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    private = [p.name for p in (PROJECT / "dist").rglob("*") if p.name in ("workbench-history.json", "reviews.json")]
    note(f"exit {done.returncode}; report exists {(PROJECT / 'IMPLEMENTATION_REPORT.html').is_file()}; dist files {sum(1 for p in (PROJECT / 'dist').rglob('*') if p.is_file())}; private files in dist {private}")
    assert done.returncode == 0 and (PROJECT / "IMPLEMENTATION_REPORT.html").is_file() and (PROJECT / "dist").is_dir()
    same(private, [])
number += 1


@suite.case(id=f"RG-{number:02d}", type=T, title="Release ZIP contents after the packaging change", feature="scripts/package_release.py", requirement="NFR-04; change request: only the completed project in the ZIP",
            technique="Selective regression (changed script)", change="C3", pre="Evidence-Aware-NEI-Complete.zip built by the changed script.",
            steps="Open the ZIP and list its entries.", input="the delivered ZIP",
            expected="The ZIP passes its integrity check; it contains the Final Report, the pipeline package, backend, frontend, tests and docs; it does not contain the old Progress Report, the workbench history, the review file, dist/ or caches.")
def _(note):
    with zipfile.ZipFile(PROJECT.parent / "Evidence-Aware-NEI-Complete.zip") as archive:
        names, bad = archive.namelist(), archive.testzip()
    has = lambda text: any(text in n for n in names)  # noqa: E731
    wanted = {w: has(w) for w in ("Final Report", "pipeline/controller.py", "backend/server.mjs", "frontend/app.js", "tests/test_pipeline.py", "docs/DOCUMENTATION.md")}
    unwanted = {w: has(w) for w in ("Progress Report", "workbench-history.json", "data/hard/reviews.json", "/dist/", "__pycache__")}
    note(f"entries {len(names)}; integrity {'ok' if bad is None else bad}; missing {[k for k, v in wanted.items() if not v]}; unwanted present {[k for k, v in unwanted.items() if v]}")
    assert bad is None and all(wanted.values()) and not any(unwanted.values())


(PROJECT / "tests/assignment3/evidence/logs/legacy-40-percent-tests.tap.log").write_text(legacy_out, encoding="utf-8")
sys.exit(suite.finish())
