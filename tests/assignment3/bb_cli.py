"""Black-box tests of the command line (python -m pipeline ...).

The commands run as separate processes on private copies of the project data
(NEI_ROOT), exactly as a user would run them. Only the printed output, the exit
code and the files written are checked.
"""
import json
import os
import subprocess
import sys
import time

from a3 import PROJECT, Suite, same

suite = Suite("blackbox-cli")
T = "Black-box"
FULL = suite.workspace("data", "artifacts")
for stale in ("artifacts/workbench-history.json", "data/hard/reviews.json"):
    (FULL / stale).unlink(missing_ok=True)
PRE = "Private copy of the delivered workspace (11 of 11 stages complete, provisional run)."


def cli(*arguments, root=FULL):
    env = dict(os.environ, NEI_ROOT=str(root), PYTHONIOENCODING="utf-8")
    started = time.perf_counter()
    command = [sys.executable, "-m", "pipeline", *arguments]
    if os.environ.get("A3_COVERAGE_FILE"):  # set by run_all.py: also measure the code run by each command
        command = [sys.executable, "-m", "coverage", "run", "--parallel-mode", "--branch", "--source=pipeline", "--data-file=" + os.environ["A3_COVERAGE_FILE"], "-m", "pipeline", *arguments]
    done = subprocess.run(command, cwd=PROJECT, env=env, capture_output=True, text=True, encoding="utf-8")
    return done.returncode, done.stdout + done.stderr, time.perf_counter() - started


def last_line(text):
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1][:150] if lines else "(no output)"


@suite.case(id="BB-63", type=T, title="status command", feature="Command line / pipeline", requirement="NFR-02 / NFR-05",
            technique="Equivalence partitioning (valid)", pre=PRE, steps="Run: python -m pipeline status", input="status",
            expected="Exit code 0; 11 lines, one per stage P01 to P11, each showing COMPLETED.")
def _(note):
    code, out, _ = cli("status")
    lines = [line for line in out.splitlines() if line[:1] == "P"]
    note(f"exit {code}; stage lines {len(lines)}; COMPLETED {sum('COMPLETED' in line for line in lines)}; first '{lines[0][:60].strip()}'")
    same([code, len(lines), sum("COMPLETED" in line for line in lines)], [0, 11, 11])


@suite.case(id="BB-64", type=T, title="replay command (NFR-01 acceptance test)", feature="Command line / reproducibility", requirement="NFR-01 / FR-11",
            technique="Equivalence partitioning (valid)", pre=PRE, steps="Run: python -m pipeline replay --output <file>", input="replay --output report.json",
            expected="Exit code 0; 16 comparison lines, all 'ok'; summary '16 of 16 values within 1e-06: PASSED'; a note that the bundle is provisional; the report file is written with passed = true.")
def _(note):
    report = FULL / "replay-report.json"
    code, out, seconds = cli("replay", "--output", str(report))
    rows = [line for line in out.splitlines() if " original " in line]
    saved = json.loads(report.read_text(encoding="utf-8"))
    summary = next(line for line in out.splitlines() if "values within" in line)
    note(f"exit {code}; comparison lines {len(rows)}; ok {sum(line.rstrip().endswith('ok') for line in rows)}; '{summary}'; provisional note {'provisional' in out}; report passed {saved['passed']}; max difference {saved['max_difference']}; {seconds:.1f} s")
    same([code, len(rows), sum(line.rstrip().endswith("ok") for line in rows)], [0, 16, 16])
    assert "16 of 16 values within 1e-06: PASSED" in out and "provisional" in out and saved["passed"] is True


@suite.case(id="BB-65", type=T, title="replay detects a changed result", feature="Command line / reproducibility", requirement="NFR-01",
            technique="Boundary value analysis (tolerance 0.000001)", pre=PRE + " Two edited copies of the replay bundle.",
            steps="Copy the bundle and add 0.0000005 to one original metric; replay it. Copy again and add 0.000002; replay it.",
            input="original value + 5e-7; original value + 2e-6",
            expected="+5e-7: exit 0, PASSED (inside the tolerance). +2e-6: exit 1, '15 of 16', FAILED, and exactly one line marked MISMATCH.")
def _(note):
    bundle = json.loads((FULL / "artifacts/release/replay-bundle.json").read_text(encoding="utf-8"))
    results = []
    for delta in (5e-7, 2e-6):
        edited = json.loads(json.dumps(bundle))
        edited["original_metrics"][3]["value"] += delta
        path = FULL / f"bundle-{delta}.json"
        path.write_text(json.dumps(edited), encoding="utf-8")
        code, out, _ = cli("replay", "--bundle", str(path))
        results.append((code, out.count("MISMATCH"), next(line for line in out.splitlines() if "values within" in line)))
        note(f"+{delta}: exit {code}, MISMATCH lines {results[-1][1]}, '{results[-1][2]}'")
    same([results[0][0], results[0][1]], [0, 0])
    same([results[1][0], results[1][1]], [1, 1])
    assert "15 of 16" in results[1][2] and "FAILED" in results[1][2]


@suite.case(id="BB-66", type=T, title="replay with a missing bundle file", feature="Command line / reproducibility", requirement="NFR-01 / NFR-05",
            technique="Equivalence partitioning (invalid)", pre=PRE, steps="Run: python -m pipeline replay --bundle no-such-file.json",
            input="--bundle no-such-file.json", expected="Non-zero exit code; a one-line message that no replay bundle was found; no Python traceback.")
def _(note):
    code, out, _ = cli("replay", "--bundle", str(FULL / "no-such-file.json"))
    note(f"exit {code}; traceback {'Traceback' in out}; message '{last_line(out)[:70]}...'")
    assert code != 0 and "No replay bundle" in out and "Traceback" not in out


@suite.case(id="BB-67", type=T, title="replay with an unreadable or incomplete bundle", feature="Command line / reproducibility", requirement="NFR-01 / NFR-05",
            technique="Equivalence partitioning (invalid)", pre=PRE + " Three damaged bundle files.",
            steps="Replay a file containing '{bad' (not JSON); a file containing '{}' (valid JSON, no fields); a copy of the real bundle with the 'scores' field removed.",
            input="'{bad'; '{}'; bundle without 'scores'",
            expected="For each: non-zero exit code and a one-line message that explains the bundle cannot be read or is incomplete; no Python traceback.")
def _(note):
    bundle = json.loads((FULL / "artifacts/release/replay-bundle.json").read_text(encoding="utf-8"))
    del bundle["scores"]
    outcomes = []
    for name, content in (("not JSON", "{bad"), ("empty object", "{}"), ("no scores", json.dumps(bundle))):
        path = FULL / "damaged.json"
        path.write_text(content, encoding="utf-8")
        code, out, _ = cli("replay", "--bundle", str(path))
        outcomes.append((code, "Traceback" in out))
        note(f"{name}: exit {code}, traceback {'Traceback' in out}, last line '{last_line(out)[:80]}'")
    assert all(code != 0 and not traceback for code, traceback in outcomes), "a damaged bundle produced a Python traceback instead of a message"


@suite.case(id="BB-78", type=T, title="replay with a complete bundle whose contents are damaged", feature="Command line / reproducibility", requirement="NFR-01 / NFR-05",
            technique="Equivalence partitioning (invalid)", pre=PRE + " Four copies of the real bundle, each with one field damaged. Case added in round 3 for the error handling written for D-04.",
            steps="Replay a copy with 'scores' set to an empty object; with 'scores' set to a text; with 'temperature' set to a text; with 'class_order' cut to one label.",
            input="scores = {}; scores = \"damaged\"; temperature = \"hot\"; class_order = [\"SUPPORT\"]",
            expected="For each: non-zero exit code and a one-line message that the bundle could not be replayed because its contents are damaged; no Python traceback.")
def _(note):
    bundle = json.loads((FULL / "artifacts/release/replay-bundle.json").read_text(encoding="utf-8"))
    outcomes = []
    for name, change in (("scores empty", {"scores": {}}), ("scores text", {"scores": "damaged"}), ("temperature text", {"temperature": "hot"}), ("one class", {"class_order": ["SUPPORT"]})):
        path = FULL / "damaged.json"
        path.write_text(json.dumps({**bundle, **change}), encoding="utf-8")
        code, out, _ = cli("replay", "--bundle", str(path))
        outcomes.append((code, "Traceback" in out, "could not be replayed" in out))
        note(f"{name}: exit {code}, traceback {'Traceback' in out}, last line '...{last_line(out)[-62:]}'")
    assert all(code != 0 and not traceback and explained for code, traceback, explained in outcomes), "a damaged bundle produced a Python traceback instead of a message"


@suite.case(id="BB-68", type=T, title="run with unknown stage names", feature="Command line / pipeline", requirement="NFR-05",
            technique="Equivalence partitioning (invalid)", pre=PRE, steps="Run: python -m pipeline run --force P99; then: python -m pipeline run --until P99",
            input="--force P99; --until P99",
            expected="Both: non-zero exit code and a one-line message 'Unknown stage: P99'; no Python traceback; no stage is executed.")
def _(note):
    outcomes = []
    for option in ("--force", "--until"):
        code, out, _ = cli("run", option, "P99")
        outcomes.append((code, "Traceback" in out, "Unknown stage" in out))
        note(f"{option} P99: exit {code}, traceback {'Traceback' in out}, last line '{last_line(out)[:70]}'")
    assert all(code != 0 and not traceback and message for code, traceback, message in outcomes), "an unknown stage name produced a Python traceback instead of a message"


@suite.case(id="BB-69", type=T, title="Invalid command-line usage", feature="Command line", requirement="NFR-05",
            technique="Equivalence partitioning (invalid)", pre=PRE,
            steps="Run with no command; with the unknown command 'train'; with --review-policy none.",
            input="(nothing); train; run --review-policy none",
            expected="Each exits with code 2 and prints a usage message that lists the valid choices; nothing is executed.")
def _(note):
    seen = [cli(), cli("train"), cli("run", "--review-policy", "none")]
    note("; ".join(f"exit {code}: '{last_line(out)[:75]}'" for code, out, _ in seen))
    same([code for code, _, _ in seen], [2, 2, 2])
    assert "invalid choice" in seen[1][1] and "two-reviewer" in seen[2][1]


@suite.case(id="BB-70", type=T, title="run on a complete workspace reuses every checkpoint", feature="Command line / pipeline", requirement="NFR-02",
            technique="State transition", pre=PRE, steps="Run: python -m pipeline run --review-policy provisional-unreviewed",
            input="run --review-policy provisional-unreviewed",
            expected="Exit code 0; 11 lines with 'skipped'; no line with 'executed'; final line 'All 11 stages are complete.'")
def _(note):
    code, out, seconds = cli("run", "--review-policy", "provisional-unreviewed")
    note(f"exit {code}; skipped {out.count('  skipped')}; executed {out.count('  executed')}; last line '{last_line(out)}'; {seconds:.1f} s")
    same([code, out.count("  skipped"), out.count("  executed")], [0, 11, 0])
    assert "All 11 stages are complete." in out


@suite.case(id="BB-71", type=T, title="Default policy waits for the human review, and the provisional run can be restored", feature="Command line / pipeline", requirement="FR-04 / NFR-02",
            technique="State transition", pre=PRE + " No reviews recorded.",
            steps="Run: python -m pipeline run (default two-reviewer policy). Then run again with --review-policy provisional-unreviewed.",
            input="run; run --review-policy provisional-unreviewed",
            expected="First: exit 0; P05 'waiting' with '0 of 173'; P06 and P08 to P11 'blocked'; P07 skipped; the message tells the user to record the reviews. Second: exit 0 and 'All 11 stages are complete.'; training (P07) is not repeated.")
def _(note):
    code1, out1, _ = cli("run")
    waiting = next((line for line in out1.splitlines() if line.startswith("P05")), "")
    code2, out2, _ = cli("run", "--review-policy", "provisional-unreviewed")
    p07 = next((line for line in out2.splitlines() if line.startswith("P07")), "")
    note(f"default: exit {code1}; '{waiting[:60]}...'; blocked {out1.count('  blocked')}; provisional again: exit {code2}; P07 '{p07[:14].strip()}'; last line '{last_line(out2)}'")
    assert code1 == 0 and "waiting" in waiting and "0 of 173" in waiting and out1.count("  blocked") == 5 and "waiting for the hard NEI review" in out1
    assert code2 == 0 and "All 11 stages are complete." in out2 and "skipped" in p07


@suite.case(id="BB-72", type=T, title="recovery-test command (NFR-02 acceptance test)", feature="Command line / recoverability", requirement="NFR-02",
            technique="State transition (fault injection)", pre=PRE, steps="Run: python -m pipeline recovery-test",
            input="recovery-test",
            expected="Exit code 0. Run 1 completes P01 to P08 and P09 fails before its checkpoint. Run 2 skips P01 to P08 and executes P09 to P11. 'Completed stages executed again: 0. Recovery test PASSED.' The evidence report is saved.")
def _(note):
    code, out, seconds = cli("recovery-test")
    report = json.loads((FULL / "artifacts/release/recovery-report.json").read_text(encoding="utf-8"))
    summary = next((line for line in out.splitlines() if "Completed stages executed again" in line), "")
    note(f"exit {code}; '{summary[:74]}'; failed checks {out.count('FAIL  ')}; report passed {report['passed']}, re-executed {report['completed_stages_reexecuted']}; {seconds:.0f} s")
    assert code == 0 and "Completed stages executed again: 0" in out and "Recovery test PASSED" in out
    same([report["passed"], report["completed_stages_reexecuted"]], [True, 0])


RAW = suite.workspace("data/raw")


@suite.case(id="BB-73", type=T, title="Partial run from raw data with --until", feature="Command line / pipeline", requirement="FR-01 to FR-03",
            technique="Equivalence partitioning (valid)", pre="Workspace containing only data/raw (the public SciFact files).",
            steps="Run: python -m pipeline run --until P03; run the same command again.", input="run --until P03 (twice)",
            expected="First: exit 0; P01, P02 and P03 executed and no later stage is mentioned; data/pairs.json holds 1,882 pairs and no model file exists. Second: the three stages are skipped.")
def _(note):
    code, out, seconds = cli("run", "--until", "P03", root=RAW)
    pairs = json.loads((RAW / "data/pairs.json").read_text(encoding="utf-8"))
    code2, out2, _ = cli("run", "--until", "P03", root=RAW)
    note(f"first: exit {code}, executed {out.count('  executed')}, P04 mentioned {'P04' in out}, pairs {len(pairs)}, model exists {(RAW / 'artifacts/model.json').exists()}, {seconds:.1f} s; second: exit {code2}, skipped {out2.count('  skipped')}")
    same([code, out.count("  executed"), "P04" in out, len(pairs), (RAW / "artifacts/model.json").exists()], [0, 3, False, 1882, False])
    same([code2, out2.count("  skipped")], [0, 3])


BROKEN = suite.workspace("data/raw")


@suite.case(id="BB-74", type=T, title="Damaged raw data file", feature="Command line / pipeline", requirement="FR-01 / NFR-02",
            technique="Error guessing (failure scenario)", pre="Workspace containing only data/raw; the last 2,000 bytes of the corpus file are removed.",
            steps="Truncate the corpus file; run: python -m pipeline run --until P03", input="truncated corpus.jsonl",
            expected="P01 is reported as 'failed' with a reason; P02 and P03 are 'blocked'; exit code 1; no Python traceback; no pairs file is written.")
def _(note):
    corpus = next(p for p in (BROKEN / "data/raw").iterdir() if "corpus" in p.name)
    data = corpus.read_bytes()
    corpus.write_bytes(data[:-2000])
    code, out, _ = cli("run", "--until", "P03", root=BROKEN)
    first = next((line for line in out.splitlines() if line.startswith("P01")), "")
    note(f"exit {code}; '{first[:110]}'; blocked {out.count('  blocked')}; traceback {'Traceback' in out}; pairs file written {(BROKEN / 'data/pairs.json').exists()}")
    assert code == 1 and "failed" in first and out.count("  blocked") == 2 and "Traceback" not in out
    same((BROKEN / "data/pairs.json").exists(), False)


@suite.case(id="BB-75", type=T, title="resource-trial command", feature="Command line / optional model", requirement="LA03 (optional DeBERTa)",
            technique="Equivalence partitioning (valid)", pre=PRE, steps="Run: python -m pipeline resource-trial", input="resource-trial",
            expected="Exit code 0; a decision line and its reasons are printed; the report file is written; no model is downloaded or trained.")
def _(note):
    code, out, seconds = cli("resource-trial")
    report = FULL / "artifacts/pipeline/deberta-resource-trial.json"
    note(f"exit {code}; first line '{out.strip().splitlines()[0][:90]}'; report written {report.exists()}; {seconds:.1f} s")
    assert code == 0 and report.exists() and seconds < 120


ALTERED = suite.workspace("data/raw")


@suite.case(id="BB-76", type=T, title="Altered raw data that is still valid JSON", feature="Command line / pipeline", requirement="FR-01 / NFR-01",
            technique="Error guessing (failure scenario)", pre="Workspace containing only data/raw; every third corpus document that no claim refers to is removed (the file is still valid JSON Lines).",
            steps="Remove the documents; run: python -m pipeline run --until P03", input="corpus.jsonl with about one third of the unreferenced documents removed",
            expected="The experiment is fixed to one SciFact release (5,183 documents), so P01 must fail and name corpus.jsonl as not matching that release; P02 and P03 are blocked; exit code 1; no pairs file is written.")
def _(note):
    corpus = ALTERED / "data/raw/corpus.jsonl"
    claims = [json.loads(line) for name in ("claims_train.jsonl", "claims_dev.jsonl") for line in (corpus.parent / name).read_text(encoding="utf-8").splitlines()]
    used = {str(d) for claim in claims for d in list(claim["cited_doc_ids"]) + list(claim["evidence"])}
    lines, kept, spare = corpus.read_text(encoding="utf-8").splitlines(keepends=True), [], 0
    for line in lines:
        if str(json.loads(line)["doc_id"]) not in used:
            spare += 1
            if spare % 3 == 0:
                continue
        kept.append(line)
    corpus.write_text("".join(kept), encoding="utf-8", newline="")
    code, out, _ = cli("run", "--until", "P03", root=ALTERED)
    first = next((line for line in out.splitlines() if line.startswith("P01")), "")
    note(f"documents {len(lines)} -> {len(kept)}; exit {code}; '{first[:120]}'; executed {out.count('  executed')}; pairs file written {(ALTERED / 'data/pairs.json').exists()}")
    assert code == 1 and "failed" in first and "corpus.jsonl" in first, "the altered corpus was accepted without any warning"
    same((ALTERED / "data/pairs.json").exists(), False)


sys.exit(suite.finish())
