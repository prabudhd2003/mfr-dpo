#!/usr/bin/env python3
"""Which way do replayed pairs drift, and how much of a two-way anchor fights useful movement?

Review analysis (docs/EXTENSION.md amendment 2026-12-07). No training. For each run it loads the
final adapter, re-scores the token log-probabilities of every pair in the last buffer, and compares
them with the peak anchors saved when each pair entered the buffer (preference_anchors.npz).

Each response token moves either toward FORGETTING (a chosen token became less likely, or a
rejected token more likely) or in a USEFUL direction (the opposite). The one-way anchor of DAPR
penalizes only forgetting; a two-way anchor (DER++-style, Symmetric-DAPR) also penalizes useful
movement. The script reports, for the final model of each run:

    share_tokens_forgetting / share_tokens_useful   fraction of tokens moving each way
    mean_forgetting / mean_useful                   mean absolute log-probability change per token
    two_way_penalty_useful_share                    share of the two-way Huber penalty that would
                                                    fall on useful movement
    one_way_penalty / two_way_penalty               the two penalties (Huber, delta from protocol)

Rows are written per run and per behavior to RUN_DIR/analysis/anchor_direction.csv, and all runs
together to --summary if given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

import mfr_dpo
from mfr_utils import load_protocol, seed_everything

TOLERANCE = 1e-3   # anchors are stored in float16; smaller changes count as "no change"


def huber(values, delta):
    values = np.abs(values)
    return np.where(values <= delta, 0.5 * values ** 2, delta * (values - 0.5 * delta))


def direction_stats(saved, current, delta):
    """Token-level drift statistics of one set of pairs (dicts id -> chosen/rejected arrays)."""
    forgetting, useful = [], []
    for pair_id, anchor in saved.items():
        if pair_id not in current:
            continue
        chosen_change = current[pair_id]["chosen"].astype(np.float32) - anchor["chosen"].astype(np.float32)
        rejected_change = (current[pair_id]["rejected"].astype(np.float32)
                           - anchor["rejected"].astype(np.float32))
        if chosen_change.size != anchor["chosen"].size or rejected_change.size != anchor["rejected"].size:
            raise ValueError(f"token count changed for {pair_id}")
        # forgetting: chosen down (negative change) or rejected up (positive change)
        toward_forgetting = np.concatenate([-chosen_change, rejected_change])
        forgetting.append(np.clip(toward_forgetting, 0, None))
        useful.append(np.clip(-toward_forgetting, 0, None))
    if not forgetting:
        return None
    forgetting, useful = np.concatenate(forgetting), np.concatenate(useful)
    n = forgetting.size
    one_way = float(huber(forgetting, delta).sum())
    useful_penalty = float(huber(useful, delta).sum())
    two_way = one_way + useful_penalty
    is_forgetting, is_useful = forgetting > TOLERANCE, useful > TOLERANCE
    return {
        "pairs": len(saved), "tokens": n,
        "share_tokens_forgetting": float(is_forgetting.mean()),
        "share_tokens_useful": float(is_useful.mean()),
        "mean_forgetting": float(forgetting.mean()),
        "mean_useful": float(useful.mean()),
        "one_way_penalty_per_token": one_way / n,
        "two_way_penalty_per_token": two_way / n,
        "two_way_penalty_useful_share": useful_penalty / two_way if two_way > 0 else float("nan"),
    }


def analyse(run_dir, protocol, batch_size):
    settings = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
    order = settings["order"]
    n = len(order)
    if n < 2:
        raise ValueError(f"{run_dir.name}: needs at least two stages")
    final_dir = run_dir / f"stage{n}_{order[-1]}"
    last_buffer_dir = run_dir / f"stage{n - 1}_{order[-2]}"
    anchor_path = last_buffer_dir / "preference_anchors.npz"
    if not anchor_path.exists():
        raise FileNotFoundError(f"{run_dir.name}: no saved anchors ({anchor_path}); anchored runs only")
    saved = mfr_dpo.load_preference_anchors(anchor_path)
    buffer = pd.read_csv(last_buffer_dir / "buffer.csv")
    buffer = buffer[buffer["id"].isin(saved)].reset_index(drop=True)

    model, tokenizer = mfr_dpo.load_model(
        protocol["model_name"], protocol["lora_r"], adapter_path=final_dir,
        revision=protocol["model_revision"], lora_alpha=protocol["lora_alpha"],
        lora_dropout=protocol["lora_dropout"],
    )
    current = mfr_dpo.score_preference_anchors(
        model, tokenizer, buffer, batch_size=batch_size, max_tokens=protocol["max_tokens"],
        desc=f"{run_dir.name}: final token log-probs",
    )
    del model
    mfr_dpo.torch.cuda.empty_cache()

    delta = protocol["dapr_huber_delta"]
    meta = {"run_name": settings["run_name"], "method": settings["method"],
            "order_id": settings["order_id"], "seed": settings["seed"]}
    rows = []
    groups = [("all", buffer)] + list(buffer.groupby("dataset"))
    for behavior, frame in groups:
        subset = {pair_id: saved[pair_id] for pair_id in frame["id"]}
        stats = direction_stats(subset, current, delta)
        if stats:
            rows.append({**meta, "behavior": behavior, **stats})
    out = pd.DataFrame(rows)
    (run_dir / "analysis").mkdir(exist_ok=True)
    out.to_csv(run_dir / "analysis" / "anchor_direction.csv", index=False)
    print(out.round(4).to_string(index=False), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", nargs="+", required=True, help="Completed anchored runs")
    parser.add_argument("--protocol", default=str(ROOT / "configs" / "experiment_protocol.json"))
    parser.add_argument("--summary", help="Optional CSV with every run's rows")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    seed_everything(0)
    frames = []
    for run in args.run_dir:
        run_dir = Path(run).expanduser().resolve()
        existing = run_dir / "analysis" / "anchor_direction.csv"
        if existing.exists() and not args.overwrite:
            print(f"Skipping {run_dir.name}: already analysed", flush=True)
            frames.append(pd.read_csv(existing))
            continue
        try:
            frames.append(analyse(run_dir, protocol, args.batch_size))
        except Exception as error:   # keep going; one bad run should not stop the batch
            print(f"FAILED {run_dir.name}: {error}", flush=True)
    if args.summary and frames:
        summary = pd.concat(frames, ignore_index=True)
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.summary, index=False)
        print(summary[summary["behavior"] == "all"].groupby("method")[[
            "share_tokens_forgetting", "share_tokens_useful", "mean_forgetting", "mean_useful",
            "two_way_penalty_useful_share"]].mean().round(4).to_string(), flush=True)
        print(f"Saved {args.summary}", flush=True)


if __name__ == "__main__":
    main()
