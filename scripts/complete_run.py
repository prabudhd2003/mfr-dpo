#!/usr/bin/env python3
"""Write COMPLETE.json for runs that finished training but failed only the completion check.

Use case (2026-12-08): the reversed-preference DAPR runs (two stages, Stage 1 borrowed from the
`none` run) trained and saved every stage, then stopped at the final check because it required a
Stage-1 anchor file that a borrowed Stage 1 never has. run_experiment.completion_files() now
handles that case. This script applies the same rule to an existing run without retraining:
it refuses unless results.csv already holds every stage and every required file exists.

    python scripts/complete_run.py --protocol configs/reversal_protocol.json --run-dir RUN [RUN ...]
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mfr_utils import load_protocol, mark_run_complete, method_buffer_size


def load_run_experiment():
    spec = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts" / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--run-dir", nargs="+", required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    run_experiment = load_run_experiment()
    failures = 0
    for item in args.run_dir:
        run_dir = Path(item).expanduser().resolve()
        if (run_dir / "COMPLETE.json").exists():
            print(f"already complete: {run_dir.name}")
            continue
        settings = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
        order, method = list(settings["order"]), settings["method"]
        if settings.get("data_version") != protocol["data_version"]:
            raise ValueError(f"{run_dir.name}: data_version {settings.get('data_version')} "
                             f"does not match the protocol ({protocol['data_version']})")
        results = pd.read_csv(run_dir / "results.csv")
        if int(results["stage"].max()) != len(order):
            print(f"NOT finished, train it instead: {run_dir.name} "
                  f"(results up to stage {int(results['stage'].max())} of {len(order)})")
            failures += 1
            continue
        rebuild = method_buffer_size(protocol, method) != protocol["buffer_size"]
        expected = run_experiment.completion_files(
            run_dir, order, method, bool(settings.get("stage1_from")), rebuild)
        try:
            mark_run_complete(run_dir, expected)
            print(f"marked complete: {run_dir.name}")
        except FileNotFoundError as error:
            print(f"FAILED {run_dir.name}: {error}")
            failures += 1
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
