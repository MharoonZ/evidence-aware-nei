"""Run every Assignment 3 test file and keep the evidence.

    python tests/assignment3/run_all.py <round-name>

Writes one log per suite to tests/assignment3/evidence/logs/<round-name>/ and copies the
result files to tests/assignment3/results/<round-name>/. Coverage is measured for the
Node.js backend (node --experimental-test-coverage), the Python pipeline (coverage.py,
statement and branch) and frontend/app.js (browser precise coverage, written by ui.mjs).
"""
from datetime import datetime
from pathlib import Path
import os
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[2]
A3 = PROJECT / "tests/assignment3"
ROUND = sys.argv[1] if len(sys.argv) > 1 else "run"
LOGS, RESULTS = A3 / "evidence/logs" / ROUND, A3 / "results"
LOGS.mkdir(parents=True, exist_ok=True)
for old in RESULTS.glob("*.json"):
    old.unlink()
PY = sys.executable
SUMMARY = [f"# Assignment 3 test run '{ROUND}', started {datetime.now():%Y-%m-%d %H:%M:%S}", ""]
COV = LOGS / "python.coverage"


def step(name, command, env=None):
    started = datetime.now()
    done = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8", **(env or {})))
    header = f"# {name}\n# started {started:%Y-%m-%d %H:%M:%S}\n# command: {' '.join(str(c) for c in command)}\n\n"
    (LOGS / f"{name}.log").write_text(header + done.stdout + done.stderr + f"\n# exit code: {done.returncode}\n", encoding="utf-8")
    SUMMARY.append(f"{name:<44} exit {done.returncode}   {(datetime.now() - started).seconds:>3} s")
    print(SUMMARY[-1], flush=True)
    return done.returncode


for stale in LOGS.glob("python.coverage*"):
    stale.unlink()
codes = [
    step("01-node-blackbox-and-whitebox", ["node", "--test", "--test-reporter=spec", "--experimental-test-coverage", "--test-coverage-include=backend/**",
                                           "tests/assignment3/bb_api.mjs", "tests/assignment3/bb_api_empty.mjs", "tests/assignment3/wb_node.mjs"]),
    step("02-python-whitebox", [PY, "-m", "coverage", "run", "--branch", "--source=pipeline", f"--data-file={COV}", "tests/assignment3/wb_python.py"]),
    step("03-python-whitebox-coverage", [PY, "-m", "coverage", "report", "-m", f"--data-file={COV}"]),
    step("04-python-existing-suite-added", [PY, "-m", "coverage", "run", "--append", "--branch", "--source=pipeline", f"--data-file={COV}", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"]),
    step("05-python-whitebox-plus-existing-coverage", [PY, "-m", "coverage", "report", "-m", f"--data-file={COV}"]),
    step("06-cli-blackbox", [PY, "tests/assignment3/bb_cli.py"], {"A3_COVERAGE_FILE": str(COV)}),
    step("06b-python-coverage-combine", [PY, "-m", "coverage", "combine", "--append", f"--data-file={COV}", *[str(p) for p in LOGS.glob("python.coverage.*")]] if list(LOGS.glob("python.coverage.*")) else [PY, "-c", "print('no command-line coverage files')"]),
    step("06c-python-all-coverage", [PY, "-m", "coverage", "report", "-m", f"--data-file={COV}"]),
    step("07-regression", [PY, "tests/assignment3/regression.py"]),
    step("08-ui-browser", ["node", "tests/assignment3/ui.mjs"]),
]
subprocess.run([PY, "-m", "coverage", "json", f"--data-file={COV}", "-o", str(RESULTS / "coverage-python-combined.json")], cwd=PROJECT, capture_output=True)
(RESULTS / ROUND).mkdir(parents=True, exist_ok=True)
for result in RESULTS.glob("*.json"):
    shutil.copy(result, RESULTS / ROUND / result.name)
shots = A3 / "evidence/screenshots"
if shots.is_dir():
    shutil.copytree(shots, A3 / "evidence" / f"screenshots-{ROUND}", dirs_exist_ok=True)
for stale in LOGS.glob("python.coverage*"):
    stale.unlink()
SUMMARY += ["", f"exit codes: {codes}"]
(LOGS / "00-summary.log").write_text("\n".join(SUMMARY) + "\n", encoding="utf-8")
print("exit codes:", codes)
