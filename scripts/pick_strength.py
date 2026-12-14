"""Apply DAPR's development rule to candidate settings of one method (CPU only, read-only).

Rule (docs/EXTENSION.md): on the 8 development cells (orders 1-4, seeds 0-1, validation pairs),
drop every candidate whose mean newest-task accuracy is more than `new_learning_tolerance_points`
below the reference (Random), then pick the candidate with the highest mean final average.

    python scripts/pick_strength.py --artifacts artifacts \
        --methods dapr_seq_0p001,dapr_seq_0p003,dapr_seq_0p01
The last line printed is "PICK <method>".
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mfr_analysis  # noqa: E402
import mfr_stats  # noqa: E402
from mfr_utils import load_protocol  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--methods", required=True, help="comma-separated candidates")
    parser.add_argument("--reference", default="random")
    parser.add_argument("--protocol", default=str(ROOT / "configs" / "experiment_protocol.json"))
    args = parser.parse_args()
    candidates = [m.strip() for m in args.methods.split(",") if m.strip()]
    tolerance = float(load_protocol(args.protocol)["new_learning_tolerance_points"])

    # Skip run folders this user cannot read (other people's runs in a shared artifacts folder).
    _glob = mfr_analysis.glob.glob

    def readable(path):
        settings = os.path.join(path, "settings.json")
        return os.access(path, os.R_OK | os.X_OK) and (not os.path.exists(settings) or os.access(settings, os.R_OK))

    mfr_analysis.glob.glob = lambda pattern, *a, **k: [x for x in _glob(pattern, *a, **k) if readable(x)]
    runs = mfr_analysis.load_runs(args.artifacts, quiet=True, completed_only=True)
    mfr_analysis.glob.glob = _glob
    runs["method"] = runs["method"].astype(str)
    runs = runs[runs["method"].isin(candidates + [args.reference])]
    cells = mfr_stats.cell_metrics(runs)
    cells = cells[cells["order_id"].astype(int).isin([1, 2, 3, 4]) & cells["seed"].astype(int).isin([0, 1])]
    counts = cells.groupby("method").size()
    missing = {m: int(counts.get(m, 0)) for m in candidates + [args.reference] if counts.get(m, 0) != 8}
    if missing:
        sys.exit(f"not all 8 development cells are complete (cells found: {missing})")
    means = cells.groupby("method")[["retention", "final_task", "final_average"]].mean()
    if means["final_average"].max() <= 1.0:
        means = means * 100.0
    floor = means.loc[args.reference, "final_task"] - tolerance
    print(means.loc[candidates + [args.reference]].round(2).to_string())
    print(f"newest-task floor: {floor:.2f} ({args.reference} minus {tolerance:g} points)")
    eligible = [m for m in candidates if means.loc[m, "final_task"] >= floor]
    if not eligible:
        sys.exit("no candidate passes the newest-task rule")
    print("PICK", max(eligible, key=lambda m: means.loc[m, "final_average"]))


if __name__ == "__main__":
    main()
