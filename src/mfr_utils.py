"""Seeding, frozen-protocol loading, hashing, and run bookkeeping."""

import hashlib
import importlib.metadata as meta
import json
import re
import os
from pathlib import Path
import random
import socket
import subprocess
import tempfile


SCIENTIFIC_CODE_PATHS = (
    "scripts/run_experiment.py",
    "scripts/run_joint_training.py",
    "src/mfr_cache.py",
    "src/mfr_data.py",
    "src/mfr_dpo.py",
    "src/mfr_replay.py",
    "src/mfr_utils.py",
)
STAGE1_ALGORITHM_VERSION = "1.0"
# Llama 3.x chat templates insert today's date (strftime_now) into every prompt. Pinning it to the
# template's own fallback date keeps prompts, token counts, and reference caches identical across
# days. Templates without strftime_now (e.g. Qwen2.5) are unchanged.
FIXED_CHAT_TEMPLATE_DATE = "26 Jul 2024"


def seed_everything(seed):
    """Seed Python, NumPy and Torch without forcing slow deterministic kernels."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def stage_seed(seed, stage):
    """Stable seed for one stage of one run."""
    return int(seed) * 1000 + int(stage)


DEFAULT_BEHAVIORS = ("helpful", "safe", "quality")


def protocol_behaviors(protocol):
    """Behaviors a protocol trains and evaluates (the original three unless it declares more)."""
    return tuple(protocol.get("behaviors", DEFAULT_BEHAVIORS))


def buffer_seed(seed, dataset):
    """Stable method-independent seed for one behavior's buffer candidates."""
    codes = {"helpful": 1, "safe": 2, "quality": 3, "summarize": 4, "code": 5, "helpfulrev": 6}
    return int(seed) * 100 + codes.get(dataset, 9)


def load_protocol(path="configs/experiment_protocol.json"):
    """Load and minimally validate the authoritative experiment configuration."""
    with open(path) as stream:
        protocol = json.load(stream)
    required = {"protocol_version", "data_version", "model_name", "model_revision", "orders",
                "lora_r", "lora_alpha", "lora_dropout", "epochs", "learning_rate", "beta",
                "new_per_step", "old_per_step", "buffer_size", "refreshes",
                "fmcr_velocity_decay", "fmcr_forecast_horizon"}
    required |= {"anchor_strength", "dapr_huber_delta", "mir_lookahead_steps",
                 "ewc_coefficients", "ewc_fisher_pairs", "ewc_fisher_batch_size",
                 "joint_seeds"}
    missing = required - set(protocol)
    if missing:
        raise ValueError(f"protocol is missing {sorted(missing)}")
    replay_share = protocol["old_per_step"] / (protocol["new_per_step"] + protocol["old_per_step"])
    if abs(replay_share - 0.10) > 1e-12:
        raise ValueError(f"protocol replay share is {replay_share:.3%}, expected 10%")
    if protocol["epochs"] != 1:
        raise ValueError("this experiment runner supports exactly one epoch; set epochs to 1")
    if protocol["lora_alpha"] <= 0 or not 0 <= protocol["lora_dropout"] < 1:
        raise ValueError("invalid LoRA alpha/dropout in protocol")
    if not 0 <= protocol["fmcr_velocity_decay"] < 1:
        raise ValueError("fmcr_velocity_decay must be in [0, 1)")
    if protocol["fmcr_forecast_horizon"] <= 0:
        raise ValueError("fmcr_forecast_horizon must be positive")
    if protocol["anchor_strength"] < 0 or protocol["dapr_huber_delta"] <= 0:
        raise ValueError("invalid DAPR/COPR anchor strength or Huber delta")
    if not isinstance(protocol["mir_lookahead_steps"], int) or protocol["mir_lookahead_steps"] <= 0:
        raise ValueError("mir_lookahead_steps must be a positive integer")
    known_methods = set(protocol.get("methods", [])) | set(protocol.get("secondary_methods", []))
    for method, strength in protocol.get("anchor_strength_overrides", {}).items():
        if method not in known_methods:
            raise ValueError(f"anchor-strength override names unknown method {method!r}")
        if not isinstance(strength, (int, float)) or strength < 0:
            raise ValueError(f"anchor-strength override for {method!r} must be non-negative")
    for method, old_per_step in protocol.get("old_per_step_overrides", {}).items():
        if method not in known_methods:
            raise ValueError(f"old_per_step override names unknown method {method!r}")
        if not isinstance(old_per_step, int) or old_per_step < 0:
            raise ValueError(f"old_per_step override for {method!r} must be a non-negative integer")
    for method, size in protocol.get("buffer_size_overrides", {}).items():
        if method not in known_methods:
            raise ValueError(f"buffer-size override names unknown method {method!r}")
        if not isinstance(size, int) or size <= 0:
            raise ValueError(f"buffer-size override for {method!r} must be a positive integer")
    for method, coefficient in protocol.get("ewc_coefficients", {}).items():
        if method not in known_methods:
            raise ValueError(f"EWC coefficient names unknown method {method!r}")
        if not isinstance(coefficient, (int, float)) or coefficient < 0:
            raise ValueError(f"EWC coefficient for {method!r} must be non-negative")
    if not isinstance(protocol["ewc_fisher_pairs"], int) or protocol["ewc_fisher_pairs"] <= 0:
        raise ValueError("ewc_fisher_pairs must be a positive integer")
    if (not isinstance(protocol["ewc_fisher_batch_size"], int)
            or protocol["ewc_fisher_batch_size"] <= 0):
        raise ValueError("ewc_fisher_batch_size must be a positive integer")
    seeds = protocol.get("seeds", [])
    extension_seeds = protocol.get("extension_seeds", [])
    extension_methods = protocol.get("extension_methods", [])
    if set(seeds) & set(extension_seeds):
        raise ValueError("extension_seeds must not overlap the confirmation seeds")
    if extension_seeds and not extension_methods:
        raise ValueError("extension_seeds require a non-empty extension_methods list")
    if unknown := [method for method in extension_methods if method not in known_methods]:
        raise ValueError(f"extension_methods names unknown methods {unknown}")
    if extension_methods and "none" not in extension_methods:
        raise ValueError("extension_methods must include none, which supplies Stage 1 for the others")
    behaviors = protocol_behaviors(protocol)
    if len(set(behaviors)) != len(behaviors) or any("_" in name for name in behaviors):
        raise ValueError("behaviors must be unique names without underscores")
    for key, order in protocol["orders"].items():
        if sorted(order) != sorted(behaviors):
            raise ValueError(f"order {key} {order} is not one pass over the behaviors {list(behaviors)}")
    joint_seeds = protocol["joint_seeds"]
    if (not isinstance(joint_seeds, list) or not joint_seeds
            or any(not isinstance(seed, int) or seed < 0 for seed in joint_seeds)
            or len(joint_seeds) != len(set(joint_seeds))):
        raise ValueError("joint_seeds must be a non-empty list of unique non-negative integers")
    return protocol


def allowed_seeds(protocol, method):
    """Seeds a method may run with: the confirmation seeds, plus the predeclared two-look
    extension seeds for the extension methods only (see docs/FREEZE.md)."""
    seeds = list(protocol.get("seeds", []))
    if method in protocol.get("extension_methods", []):
        seeds += list(protocol.get("extension_seeds", []))
    return seeds


def pin_chat_template_date(tokenizer, date=FIXED_CHAT_TEMPLATE_DATE):
    """Replace a date-dependent chat template with a fixed date, in place. Returns the tokenizer."""
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str) and "strftime_now" in template:
        pinned = template.replace('strftime_now("%d %b %Y")', f'"{date}"')
        pinned = pinned.replace("strftime_now('%d %b %Y')", f'"{date}"')
        # Llama 3.x also tests `strftime_now is defined`; that test is harmless once every call is
        # replaced (both branches then use the fixed date). Any remaining call is an unknown form.
        if re.search(r"strftime_now\s*\(", pinned):
            raise ValueError("chat template uses strftime_now in an unrecognized form; cannot pin date")
        tokenizer.chat_template = pinned
    return tokenizer


def method_old_per_step(protocol, method):
    """Return the recorded replay budget for one method."""
    return int(protocol.get("old_per_step_overrides", {}).get(method, protocol["old_per_step"]))


def method_buffer_size(protocol, method):
    """Return the replay-buffer size for one method (D3 buffer-size variants override it).

    Stage 1 never depends on this: the buffer is filled only after Stage 1 ends. The settings key
    `buffer_size` therefore stays the protocol value, so these variants keep the same Stage-1
    fingerprint and can reuse the `none` run's Stage-1 checkpoint.
    """
    return int(protocol.get("buffer_size_overrides", {}).get(method, protocol["buffer_size"]))


def method_anchor_strength(protocol, method):
    """Return the recorded anchor coefficient for one method."""
    return float(
        protocol.get("anchor_strength_overrides", {}).get(method, protocol["anchor_strength"])
    )


def method_ewc_coefficient(protocol, method):
    """Return the frozen LoRA-EWC coefficient, or zero for a non-EWC method."""
    return float(protocol.get("ewc_coefficients", {}).get(method, 0.0))


def file_sha256(path, chunk_size=1024 * 1024):
    """SHA-256 digest of a local file."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scientific_code_sha256(repo_dir="."):
    """Hash only code that can change training/scoring, independent of Git history."""
    root = Path(repo_dir)
    digest = hashlib.sha256()
    for relative in SCIENTIFIC_CODE_PATHS:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"scientific code file is missing: {path}")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def stage1_compatibility_sha256(settings):
    """Fingerprint only the frozen Stage-1 algorithm and inputs.

    Replay selection is inactive in Stage 1. Keeping this signature separate from the full code
    hash allows audited replay-only extensions to borrow an existing Stage-1 checkpoint while full
    resume validation remains strict.
    """
    keys = (
        "data_version", "data_manifest_sha256", "model_name", "model_revision", "order_id", "order",
        "seed", "lr", "beta", "new_per_step", "max_tokens", "buffer_size", "micro_batch",
        "lora_r", "lora_alpha", "lora_dropout", "epochs",
    )
    payload = {
        "stage1_algorithm_version": STAGE1_ALGORITHM_VERSION,
        **{key: settings.get(key) for key in keys},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def save_json_atomic(value, path):
    """Write JSON through a temporary file in the destination directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def validate_stage1_source(settings, source_settings):
    """Reject a borrowed stage-1 checkpoint produced by an incompatible run."""
    keys = ("data_version", "data_manifest_sha256", "model_name", "model_revision",
            "order_id", "order", "seed", "lr", "beta", "new_per_step", "max_tokens",
            "buffer_size", "lora_r", "lora_alpha", "lora_dropout", "epochs")
    mismatches = {key: (settings.get(key), source_settings.get(key))
                  for key in keys if settings.get(key) != source_settings.get(key)}
    source_signature = source_settings.get("stage1_compatibility_sha256")
    current_signature = settings.get("stage1_compatibility_sha256")
    if source_signature is not None and current_signature != source_signature:
        mismatches["stage1_compatibility_sha256"] = (current_signature, source_signature)
    elif source_signature is None:
        # Explicit legacy path for the completed v2/protocol-2.1 grid. Those runs predate the
        # separate Stage-1 fingerprint but record their full code hash and Git commit. Exact Stage-1
        # settings above must still match. Future protocols may not use this compatibility path.
        legacy_ok = (
            source_settings.get("protocol_version") == "2.1"
            and source_settings.get("data_version") == "v2"
            and source_settings.get("method") == "none"
            and bool(source_settings.get("scientific_code_sha256"))
            and bool(source_settings.get("git_commit"))
        )
        if not legacy_ok:
            mismatches["stage1_compatibility_sha256"] = (current_signature, source_signature)
    if mismatches:
        detail = ", ".join(f"{key}: {left!r} != {right!r}"
                           for key, (left, right) in mismatches.items())
        raise ValueError(f"incompatible stage-1 source: {detail}")
    return True


def validate_resume_settings(settings, saved):
    """Reject a resume that would combine different code or scientific settings in one run."""
    keys = ("run_name", "order_id", "order", "method", "seed", "protocol_version", "data_version",
            "data_manifest_sha256", "model_name", "model_revision", "lr", "beta", "new_per_step",
            "old_per_step", "max_tokens", "buffer_size", "refreshes", "lora_r", "lora_alpha",
            "lora_dropout", "epochs", "micro_batch", "fmcr_velocity_decay",
            "fmcr_forecast_horizon", "anchor_strength", "dapr_huber_delta",
            "mir_lookahead_steps", "cpmr_rule", "dapr_rule", "mir_dpo_rule",
            "copr_adapted_rule", "ewc_rule", "ewc_coefficient", "ewc_fisher_pairs",
            "ewc_fisher_batch_size", "stage1_run_name", "scientific_code_sha256",
            "buffer_size_override")
    mismatches = {key: (settings.get(key), saved.get(key))
                  for key in keys if settings.get(key) != saved.get(key)}
    if mismatches:
        detail = ", ".join(f"{key}: {left!r} != {right!r}"
                           for key, (left, right) in mismatches.items())
        raise ValueError(f"incompatible resume: {detail}")
    return True


def mark_run_complete(run_dir, expected_paths):
    """Create a completion marker only after all required run files exist."""
    missing = [str(path) for path in expected_paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"cannot complete run; missing {missing}")
    save_json_atomic({"complete": True, "files": [str(Path(path).name) for path in expected_paths]},
                     Path(run_dir) / "COMPLETE.json")


def run_info(repo_dir="."):
    """Machine, package, and repository provenance for a run."""
    info = {
        "git_commit": _git_commit(repo_dir, short=False),
        "git_dirty": _git_dirty(repo_dir),
        "scientific_code_sha256": scientific_code_sha256(repo_dir),
        "gpu": _gpu_name(),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "packages": _versions(),
        "deterministic_gpu_kernels": False,
    }
    try:
        import datetime
        info["started"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    except Exception:
        pass
    return info


def _git_commit(repo_dir, short=True):
    try:
        command = ["git", "-C", str(repo_dir), "rev-parse"]
        if short:
            command.append("--short")
        command.append("HEAD")
        result = subprocess.run(command,
                                capture_output=True, text=True, timeout=15)
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _git_dirty(repo_dir):
    try:
        result = subprocess.run(["git", "-C", str(repo_dir), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=15)
        return bool(result.stdout.strip())
    except Exception:
        return None


def _gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "unknown"


def _versions():
    import sys
    out = {"python": sys.version.split()[0]}
    for package in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "datasets",
                    "pandas", "numpy"):
        try:
            out[package] = meta.version(package)
        except Exception:
            out[package] = "not installed"
    return out
