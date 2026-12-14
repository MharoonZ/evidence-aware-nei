"""Command line for the batch pipeline.

  python -m pipeline run                     run every stage that is not complete
  python -m pipeline run --until P07         stop after a stage
  python -m pipeline run --force P07         execute a stage again
  python -m pipeline run --review-policy provisional-unreviewed
  python -m pipeline status                  show the checkpoint of each stage
  python -m pipeline replay                  recompute the 16 metrics from the replay bundle
  python -m pipeline recovery-test           interrupt P09 in a temporary copy and restart
  python -m pipeline resource-trial          record whether DeBERTa could run here
"""
import argparse
import json
import sys

from .common import read_json, workspace_root
from .controller import REVIEW_POLICIES, PipelineController


def command_run(args):
    controller = PipelineController(review_policy=args.review_policy)
    force = "all" if args.force == ["all"] else (args.force or [])
    unknown = [s for s in force if s not in controller.order] if force != "all" else []
    if args.until and args.until not in controller.order:
        unknown.append(args.until)
    if unknown:
        sys.exit(f"Unknown stage: {', '.join(unknown)}. Stages are {controller.order[0]} to {controller.order[-1]}.")
    result = controller.run(until=args.until, force=force)
    if result["waiting"]:
        print("\nThe pipeline is waiting for the hard NEI review. Start the app (npm start), open the Hard NEI review page "
              "and record two reviews per candidate, then run this command again.")
    elif result["complete"]:
        print("\nAll 11 stages are complete.")
    return 0 if result["ok"] else 1


def command_status(args):
    for row in PipelineController().status():
        print(f"{row['id']}  {row['status']:<10} {row['name']:<40} {row['message'] or ''}")
    return 0


BUNDLE_FIELDS = ("run_id", "model", "class_order", "temperature", "tolerance", "provisional", "metric_settings", "scores", "original_metrics")


def command_replay(args):
    from .validator import replay
    path = args.bundle or workspace_root() / "artifacts/release/replay-bundle.json"
    try:
        bundle = read_json(path)
    except FileNotFoundError:
        sys.exit(f"No replay bundle at {path}. Run the pipeline through P11 first.")
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        sys.exit(f"{path} is not a readable JSON file ({error}). Run the pipeline through P11 to write a new replay bundle.")
    missing = [key for key in BUNDLE_FIELDS if not isinstance(bundle, dict) or key not in bundle]
    if missing:
        sys.exit(f"{path} is not a complete replay bundle; missing: {', '.join(missing)}.")
    try:
        report = replay(bundle)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError) as error:
        sys.exit(f"{path} could not be replayed: its contents are damaged ({type(error).__name__}: {error}).")
    for row in report["rows"]:
        print(f"{row['test']:<5} {row['calibration']:<13} {row['metric']:<9} original {row['original']:.12f}  "
              f"reproduced {row['reproduced']:.12f}  difference {row['difference']:.1e}  {'ok' if row['passed'] else 'MISMATCH'}")
    print(f"\n{report['values_passed']} of {report['expected_values']} values within {report['tolerance']}: "
          f"{'PASSED' if report['passed'] else 'FAILED'}")
    if report["provisional"]:
        print("Note: this bundle is from a provisional run without human-reviewed hard NEI.")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
    return 0 if report["passed"] else 1


def command_recovery(args):
    from .recovery import REPORT, run_recovery_test
    report = run_recovery_test(workspace_root())
    print()
    for name, passed in report["checks"].items():
        print(f"{'ok  ' if passed else 'FAIL'}  {name}")
    print(f"\nCompleted stages executed again: {report['completed_stages_reexecuted']}. "
          f"Recovery test {'PASSED' if report['passed'] else 'FAILED'}. Report: {REPORT}")
    return 0 if report["passed"] else 1


def command_trial(args):
    from .resource_trial import REPORT, run_trial
    report = run_trial(workspace_root())
    print(report["decision"])
    for reason in report["reasons"]:
        print("  - " + reason)
    print(f"Report: {REPORT}")
    return 0


def main():
    parser = argparse.ArgumentParser(prog="python -m pipeline", description="Evidence Aware NEI batch pipeline (P01 to P11)")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run every stage that is not complete and valid")
    run.add_argument("--until", metavar="STAGE", help="last stage to run, for example P07")
    run.add_argument("--force", metavar="STAGE", nargs="+", help="stages to execute again, or 'all'")
    run.add_argument("--review-policy", choices=REVIEW_POLICIES, help="how hard NEI candidates are accepted (default: two-reviewer)")
    run.set_defaults(handler=command_run)
    commands.add_parser("status", help="show the checkpoint of each stage").set_defaults(handler=command_status)
    replay = commands.add_parser("replay", help="recompute the 16 metrics from the replay bundle")
    replay.add_argument("--bundle", help="path to a replay-bundle.json (default: the one in artifacts/release)")
    replay.add_argument("--output", help="also save the comparison report to this file")
    replay.set_defaults(handler=command_replay)
    commands.add_parser("recovery-test", help="NFR-02: interrupt P09 and restart").set_defaults(handler=command_recovery)
    commands.add_parser("resource-trial", help="record whether the optional DeBERTa model could run here").set_defaults(handler=command_trial)
    args = parser.parse_args()
    sys.exit(args.handler(args))


if __name__ == "__main__":
    main()
