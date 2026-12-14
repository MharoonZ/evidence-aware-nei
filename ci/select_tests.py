"""Change impact analysis: decide which pipeline jobs a change needs.

    python ci/select_tests.py <base-ref> <head-ref>

Reads the files changed between the two commits and maps them to the test suites and
build steps that can be affected. This is a fixed rule table, not a learned model: it
must never skip a suite that a change could break, so every unknown path selects
everything. The result is written to $GITHUB_OUTPUT (for later jobs) and to the job
summary.
"""
import json
import os
import subprocess
import sys

# First matching rule wins. Suites: node (API and model tests), python (pipeline unit
# tests), a3node / a3python / a3cli (Assignment 3 suites), image (container build + deploy).
RULES = [
    (("docs/", "README.md", "DATA_ATTRIBUTION.md", "IMPLEMENTATION_REPORT.html", ".gitignore"), set(), "documentation"),
    (("tests/assignment3/evidence/", "tests/assignment3/results/", "tests/assignment3/README.md"), set(), "stored test evidence"),
    (("ci/", ".github/"), {"ci"}, "CI/CD automation"),
    (("frontend/",), {"node", "image"}, "browser workbench"),
    (("backend/",), {"node", "a3node", "image"}, "backend"),
    (("pipeline/", "requirements"), {"python", "a3python", "a3cli", "node", "image"}, "pipeline"),
    (("data/", "artifacts/"), {"node", "python", "a3node", "a3python", "image"}, "data or model"),
    (("tests/assignment3/",), {"a3node", "a3python", "a3cli"}, "Assignment 3 tests"),
    (("tests/",), {"node", "python"}, "project tests"),
    (("Dockerfile", ".dockerignore", "package.json"), {"node", "image"}, "build definition"),
]
ALL = {"node", "python", "a3node", "a3python", "a3cli", "image", "ci"}


def classify(path):
    for prefixes, suites, area in RULES:
        if any(path == p or path.startswith(p) for p in prefixes):
            return suites, area
    if path.endswith(".docx") or path.endswith(".pdf") or path.endswith(".xlsx"):
        return set(), "documentation"
    return ALL, "unclassified (runs everything)"


def main():
    base, head = sys.argv[1], sys.argv[2]
    full = os.environ.get("FORCE_FULL") == "true" or not base.strip("0")
    files = []
    if not full:
        diff = subprocess.run(["git", "diff", "--name-only", base, head], capture_output=True, text=True)
        if diff.returncode != 0:
            full = True
        else:
            files = [f for f in diff.stdout.splitlines() if f]
    selected, areas = set(), {}
    if full:
        selected = set(ALL)
    for f in files:
        suites, area = classify(f)
        selected |= suites
        areas.setdefault(area, []).append(f)
    if "ci" in selected:  # a change to the pipeline itself is checked by running all of it
        selected = set(ALL)
    result = {name: name in selected for name in sorted(ALL - {"ci"})}
    result["docs_only"] = not selected
    lines = ["## Change impact analysis", "",
             f"Compared `{base[:7]}` with `{head[:7]}`: {len(files)} changed file(s)." if not full else "Full run: no usable base commit, a manual run, or a nightly run.", ""]
    if areas:
        lines += ["| Area | Files |", "|---|---|"] + [f"| {a} | {len(v)} |" for a, v in areas.items()] + [""]
    lines += ["| Job group | Runs |", "|---|---|"] + [f"| {k} | {'yes' if v else 'skipped'} |" for k, v in result.items() if k != "docs_only"]
    text = "\n".join(lines)
    print(text)
    print(json.dumps(result))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf8") as out:
            for k, v in result.items():
                out.write(f"{k}={'true' if v else 'false'}\n")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as out:
            out.write(text + "\n")


if __name__ == "__main__":
    main()
