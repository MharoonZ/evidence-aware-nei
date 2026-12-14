"""Shared helpers for the Assignment 3 Python test files.

A case is a function decorated with suite.case(...). It runs at once against the real
code, and its documentation fields, actual result and status are written to
tests/assignment3/results/<suite>.json after every case.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "tests/assignment3/results"
sys.path.insert(0, str(PROJECT))


class Suite:
    def __init__(self, name):
        self.name, self.rows, self.temporary = name, [], []

    def workspace(self, *copy):
        """A temporary folder; `copy` lists project-relative folders to place in it."""
        root = Path(tempfile.mkdtemp(prefix="nei-a3-"))
        for relative in copy:
            source = PROJECT / relative
            (shutil.copytree if source.is_dir() else shutil.copy)(source, root / relative) if source.is_dir() else (
                (root / relative).parent.mkdir(parents=True, exist_ok=True), shutil.copy(source, root / relative))
        self.temporary.append(root)
        return root

    def case(self, **meta):
        def register(function):
            row = dict(meta, actual="", status="Fail")
            notes = []
            self.rows.append(row)
            try:
                function(lambda text: notes.append(str(text)))
                row["status"] = "Pass"
            except AssertionError as error:
                notes.append("ASSERTION FAILED: " + (str(error).splitlines()[0] if str(error) else "condition was false"))
            except Exception as error:  # an unexpected exception is a failed case, with what happened
                notes.append(f"UNEXPECTED {type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}")
            row["actual"] = "; ".join(notes)
            print(f"{row['status'].upper():4}  {row['id']}  {row['title']}")
            self.save()
            return function
        return register

    def save(self):
        RESULTS.mkdir(parents=True, exist_ok=True)
        payload = {"suite": self.name, "executed_at": datetime.now(timezone.utc).isoformat(), "rows": self.rows}
        (RESULTS / f"{self.name}.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")

    def finish(self):
        for root in self.temporary:
            shutil.rmtree(root, ignore_errors=True)
        failed = [r["id"] for r in self.rows if r["status"] != "Pass"]
        print(f"\n{self.name}: {len(self.rows) - len(failed)} passed, {len(failed)} failed" + (f" ({', '.join(failed)})" if failed else ""))
        return 1 if failed else 0


def same(actual, expected, label="value"):
    assert actual == expected, f"{label}: expected {expected!r}, actual {actual!r}"


def close(actual, expected, tolerance=1e-12, label="value"):
    assert abs(actual - expected) <= tolerance, f"{label}: expected {expected!r}, actual {actual!r}"
