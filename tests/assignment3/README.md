# Software Testing Assignment 3: test cases and evidence

171 recorded test cases for Evidence Aware NEI Detection: 93 black-box, 54 white-box and 24 regression.
The report and the test-case workbook generated from these results are in `docs/testing/`.

## Run everything

```powershell
python tests/assignment3/run_all.py my-run
```

Takes about five minutes. Needs Node.js 20 or later, Python with the project requirements and `coverage`, and Microsoft Edge or Google Chrome for the browser cases (set `NEI_BROWSER` to the executable if it is not found). Every test file works on a temporary copy of the data and leaves the project data unchanged.

Output:

- `results/my-run/*.json`: every case with its identifier, type, feature, preconditions, steps, input, expected result, actual result and status
- `evidence/logs/my-run/*.log`: the console output of every command, including the coverage reports
- `evidence/screenshots/`: one screenshot per browser case

## Test files

| File | Cases | Type | Subject |
|---|---|---|---|
| `bb_api.mjs` | BB-01 to BB-55, BB-77 | Black-box | HTTP API on the delivered data |
| `bb_api_empty.mjs` | BB-56 to BB-62 | Black-box | HTTP API before the pipeline has run; complete two-reviewer path |
| `bb_cli.py` | BB-63 to BB-76, BB-78 | Black-box | Command line: status, run, replay, recovery-test, resource-trial |
| `ui.mjs` | UI-01 to UI-15, RG-22 to RG-24 | Black-box, regression | Browser pages, driven in headless Edge or Chrome |
| `wb_node.mjs` | WB-N01 to WB-N20 | White-box | `backend/inference.mjs`, `backend/server.mjs` |
| `wb_python.py` | WB-P01 to WB-P34 | White-box | Pipeline services and stages |
| `regression.py` | RG-01 to RG-21 | Regression | Baselines and tests of the 40% version |

`harness.mjs` and `a3.py` record the results. `run_all.py` runs all files and measures coverage.

## Recorded rounds

| Folder | Meaning | Result |
|---|---|---|
| `round1-before-fixes` | First execution, product unchanged | 166 cases, 7 failed (defects D-01 to D-07) |
| `round2-after-fixes` | After the first fixes, 3 cases added | 169 cases, 1 failed (D-08) |
| `round3-after-second-fix` | After the fix of D-08, 1 case added | 170 cases, 2 failed (D-09, D-10) |
| `round4-final` | After the fixes of D-09 and D-10, 1 case added | 171 cases, all passed |

## Other evidence

- `regression-baseline/`: file hashes recorded before the refactoring, and the unchanged tests of the 40% version
- `evidence/source-before-fixes/` and `evidence/defect-fixes.diff`: the changed source files before the fixes, and the differences
- `evidence/d10-file-replace-stress/`: stress test for defect D-10 with its output before and after the fix
- `evidence/console/`: images of log excerpts used in the report

Reviews entered by the tests use test names such as "Tester One" on temporary copies. They are not the human review of the hard NEI pairs, which is still to be done.
