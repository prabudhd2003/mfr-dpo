#!/usr/bin/env python3
"""Build data/v2rev for the reversed-preference test (course feedback).

Question: does DAPR's anchor block a LEGITIMATE preference change?
The v2 Helpful pairs are split into two halves with different prompts (seeded permutation):
  - helpful:    first half, unchanged             (stage 1: learn Helpful)
  - helpfulrev: second half, chosen <-> rejected  (stage 2: learn the REVERSED preference)
Replayed stage-1 pairs (and their anchors) pull toward the old direction while stage 2 trains the
opposite direction on new prompts. Methods are compared on how well they learn the reversal.
Every prompt appears in exactly one split, so the usual leak checks still pass.

    python scripts/prepare_data_reversal.py            # writes data/v2rev (refuses to overwrite)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import mfr_data  # noqa: E402


def halves(frame, seed):
    order = np.random.default_rng(seed).permutation(len(frame))
    cut = len(frame) // 2
    return frame.iloc[np.sort(order[:cut])].reset_index(drop=True), \
        frame.iloc[np.sort(order[cut:])].reset_index(drop=True)


def reverse(frame, split):
    out = frame.copy()
    out["source_pair_id"] = frame["id"]
    out["chosen"], out["rejected"] = frame["rejected"], frame["chosen"]
    if {"chosen_tokens", "rejected_tokens"} <= set(frame.columns):
        out["chosen_tokens"], out["rejected_tokens"] = frame["rejected_tokens"], frame["chosen_tokens"]
    out["id"] = [f"helpfulrev-{split}-{i:04d}" for i in range(len(out))]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "data" / "v2"))
    parser.add_argument("--output", default=str(ROOT / "data" / "v2rev"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"{output} already exists; refusing to overwrite")
    source = mfr_data.load_splits(args.source)   # verifies the v2 hashes
    splits = {"helpful": {}, "helpfulrev": {}}
    for split in mfr_data.SPLITS:
        keep, flip = halves(source["helpful"][split], args.seed)
        splits["helpful"][split] = keep
        splits["helpfulrev"][split] = reverse(flip, split)
    manifest = mfr_data.save_splits(splits, output, manifest={
        "data_version": "v2rev", "derived_from": "data/v2 helpful (seeded half split; second half reversed)",
        "split_seed": args.seed, "max_tokens": 1024,
        "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
        "model_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    })
    for name, info in sorted(manifest["files"].items()):
        print(f"{name:26s} {info['rows']:5d} rows")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
