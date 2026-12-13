"""CARC group-orchestration tests; no GPU or Slurm required."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_experiment_group", ROOT / "scripts" / "run_experiment_group.py"
)
GROUP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GROUP)
SUBMIT_SPEC = importlib.util.spec_from_file_location(
    "submit_carc", ROOT / "scripts" / "submit_carc.py"
)
SUBMIT = importlib.util.module_from_spec(SUBMIT_SPEC)
SUBMIT_SPEC.loader.exec_module(SUBMIT)


def test_default_group_contains_all_configured_methods():
    protocol = GROUP.load_protocol()
    assert GROUP.requested_methods(protocol, None) == [
        "none", "random", "mfr", "random_high", "lowest_margin", "fmcr", "cpmr",
        "dapr", "dapr_weak", "dapr_gated", "dapr_c", "mir_dpo", "copr_adapted",
        "ewc_100", "ewc_1000", "ewc_10000", "mfr_balanced", "mfr_at_risk",
        "der_pp", "der_pp_weak", "dapr_sym", "dapr_sym_weak", "dapr_lambda_0p003", "dapr_lambda_0p03",
        "random_old1", "random_old4", "random_buf250", "random_buf1000", "dapr_weak_old1", "dapr_weak_old4", "dapr_weak_buf250", "dapr_weak_buf1000",
        "dapr_random", "dapr_base",
        "der_pp_lambda_0p003", "der_pp_lambda_0p03", "dapr_sym_lambda_0p003", "dapr_sym_lambda_0p03",
        "dapr_chosen_only", "dapr_rejected_only", "dapr_l2", "lm_sft_1p0", "lm_sft_0p1", "lm_prevref",
        "lm_sft_0p3", "lm_sft_0p03",
        "dapr_seq_0p001", "dapr_seq_0p003", "dapr_seq_0p01",
    ]


def test_group_accepts_a_configured_subset():
    protocol = GROUP.load_protocol()
    assert GROUP.requested_methods(protocol, "none,random,mfr") == ["none", "random", "mfr"]


def test_group_resumes_after_last_saved_stage(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame({"stage": [0, 1]}).to_csv(run / "results.csv", index=False)
    assert GROUP.first_unfinished_stage(run, initial_stage=1, n_stages=3) == 2


def test_group_skips_complete_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "COMPLETE.json").write_text("{}", encoding="utf-8")
    assert GROUP.first_unfinished_stage(run, initial_stage=1, n_stages=3) is None


def test_joint_submission_accepts_all_five_frozen_seeds():
    protocol = SUBMIT.protocol()
    for seed in range(5):
        assert SUBMIT.validate_joint(SimpleNamespace(seed=seed), protocol) == seed


def test_joint_submission_rejects_an_unconfigured_seed():
    protocol = SUBMIT.protocol()
    try:
        SUBMIT.validate_joint(SimpleNamespace(seed=5), protocol)
        raise AssertionError("expected an unknown joint seed error")
    except ValueError as error:
        assert "configured joint seeds" in str(error)
