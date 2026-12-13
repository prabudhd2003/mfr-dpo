"""Review ablations (docs/EXTENSION.md amendment 2026-12-07); no GPU required."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import fake_deps
fake_deps.install()

import mfr_dpo
import mfr_replay
from mfr_replay import plan_interval
from mfr_utils import load_protocol, method_anchor_strength, protocol_behaviors
from test_extension import _buffer

ROOT = Path(__file__).resolve().parents[1]
LAMBDA_RANDOM = ("der_pp_lambda_0p003", "der_pp_lambda_0p03")
LOWEST_MARGIN = ("dapr_sym_lambda_0p003", "dapr_sym_lambda_0p03", "dapr_chosen_only",
                 "dapr_rejected_only", "dapr_l2", "lm_sft_1p0", "lm_sft_0p1", "lm_prevref",
                 "lm_sft_0p3", "lm_sft_0p03", "dapr_seq_0p001", "dapr_seq_0p003", "dapr_seq_0p01")
SEQUENCE = ("dapr_seq_0p001", "dapr_seq_0p003", "dapr_seq_0p01")


def test_review_methods_select_like_their_base_rule():
    buffer = _buffer()
    for method in LAMBDA_RANDOM:
        assert method in mfr_replay.METHODS and not mfr_replay.needs_refresh(method)
        assert plan_interval(buffer, method, 12, np.random.default_rng(3)) == \
            plan_interval(buffer, "random", 12, np.random.default_rng(3))
    for method in LOWEST_MARGIN:
        assert method in mfr_replay.METHODS and mfr_replay.needs_refresh(method)
        assert plan_interval(buffer, method, 12, np.random.default_rng(3)) == \
            plan_interval(buffer, "lowest_margin", 12, np.random.default_rng(3))


def test_review_method_families():
    assert set(mfr_dpo.TWO_WAY_LAMBDA_METHODS) <= set(mfr_dpo.SYMMETRIC_ANCHOR_METHODS)
    for method in ("dapr_chosen_only", "dapr_rejected_only", "dapr_l2", "lm_sft_1p0", "lm_sft_0p1",
                   "lm_sft_0p3", "lm_sft_0p03"):
        assert method in mfr_dpo.ANCHOR_METHODS and method not in mfr_dpo.SYMMETRIC_ANCHOR_METHODS
    assert "lm_prevref" not in mfr_dpo.ANCHOR_METHODS
    assert mfr_dpo.SEQUENCE_ANCHOR_METHODS == SEQUENCE
    for method in SEQUENCE:
        assert method in mfr_dpo.ANCHOR_METHODS and method not in mfr_dpo.SYMMETRIC_ANCHOR_METHODS
        assert method not in mfr_dpo.REVIEW_ANCHOR_METHODS
    assert mfr_dpo.PREV_REFERENCE_METHODS == ("lm_prevref",)


def test_review_protocol_settings():
    main = load_protocol(ROOT / "configs" / "experiment_protocol.json")
    configured = main["methods"] + main["secondary_methods"]
    assert set(LAMBDA_RANDOM + LOWEST_MARGIN) <= set(configured)
    expected = {"der_pp_lambda_0p003": 0.003, "der_pp_lambda_0p03": 0.03,
                "dapr_sym_lambda_0p003": 0.003, "dapr_sym_lambda_0p03": 0.03,
                "dapr_chosen_only": 0.01, "dapr_rejected_only": 0.01, "dapr_l2": 0.01,
                "lm_sft_1p0": 1.0, "lm_sft_0p1": 0.1, "lm_sft_0p3": 0.3, "lm_sft_0p03": 0.03,
                "dapr_seq_0p001": 0.001, "dapr_seq_0p003": 0.003, "dapr_seq_0p01": 0.01}
    for method, value in expected.items():
        assert method_anchor_strength(main, method) == value
    llama = load_protocol(ROOT / "configs" / "second_model_protocol.json")
    for method in ("der_pp_weak", "dapr_sym_weak"):
        assert method in llama["secondary_methods"] and method in llama["transfer_methods"]
        assert method_anchor_strength(llama, method) == 0.01
    # Amendment 2026-12-13: replay + SFT on chosen at the strength picked on Qwen-1.5B.
    assert "lm_sft_0p1" in llama["secondary_methods"] and "lm_sft_0p1" in llama["transfer_methods"]
    assert method_anchor_strength(llama, "lm_sft_0p1") == 0.1
    seven = load_protocol(ROOT / "configs" / "qwen7b_5task_protocol.json")
    assert seven["joint_seeds"] == [0, 1, 2] and len(protocol_behaviors(seven)) == 5


def test_sampled_generation_folder_name():
    from mfr_generation_eval import sampled_subdir
    assert sampled_subdir(0.7, 0) == "final_eval_t0.7_s0"


def test_review_losses_with_real_torch():
    """Runs in a clean interpreter with real torch (the other tests install a fake torch)."""
    if subprocess.run([sys.executable, "-c", "import torch"], capture_output=True).returncode:
        pytest.skip("needs real torch (run on CARC)")
    code = f"""
import sys, types
sys.path.insert(0, {str(ROOT / 'src')!r})
import numpy as np, torch
sys.modules['peft'] = types.SimpleNamespace(LoraConfig=object, PeftModel=object,
    get_peft_model=lambda *a, **k: None, prepare_model_for_kbit_training=lambda *a, **k: None)
sys.modules['transformers'] = types.SimpleNamespace(AutoModelForCausalLM=object, AutoTokenizer=object,
    BitsAndBytesConfig=object, get_linear_schedule_with_warmup=lambda *a, **k: None)
import mfr_dpo
batch = {{'n_pairs': 1, 'is_replay': [True], 'pair_ids': ['a'], 'anchor_gate_recorded': [True],
          'anchor_gate_active': [True]}}
seq_index = torch.tensor([0, 0, 1])
anchors = {{'a': {{'chosen': np.array([-1.0, -1.0]), 'rejected': np.array([-1.0])}}}}
policy = torch.zeros(2)
def reg(method, values):
    return float(mfr_dpo._anchor_regularizer(method, policy, torch.tensor(values), seq_index, batch, anchors)[0])
chosen_drop = [-1.5, -1.5, -1.0]     # only the chosen answer moved toward forgetting
rejected_rise = [-1.0, -1.0, -0.5]   # only the rejected answer moved toward forgetting
assert reg('dapr', chosen_drop) > 0 and np.isclose(reg('dapr_chosen_only', chosen_drop), reg('dapr', chosen_drop))
assert reg('dapr_rejected_only', chosen_drop) == 0.0
assert reg('dapr_chosen_only', rejected_rise) == 0.0
assert np.isclose(reg('dapr_rejected_only', rejected_rise), reg('dapr', rejected_rise))
big = [-4.0, -1.0, -1.0]             # one chosen token fell by 3: Huber caps it, L2 does not
assert np.isclose(reg('dapr', big), 2.5) and np.isclose(reg('dapr_l2', big), 4.5)
assert np.isclose(reg('dapr_l2', chosen_drop), reg('dapr', chosen_drop))   # equal inside delta
assert np.isclose(reg('lm_sft_1p0', [-2.0, -4.0, -9.0]), 3.0)              # mean chosen NLL only

# lm_prevref: the reference is the snapshot, the live weights and train mode are restored
class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(11, 6)
        self.drop = torch.nn.Dropout(0.5)
        self.head = torch.nn.Linear(6, 11)
    def forward(self, input_ids, attention_mask=None):
        return types.SimpleNamespace(logits=self.head(self.drop(self.emb(input_ids))))
model = Tiny()
batch = {{'input_ids': torch.tensor([[1, 2, 3, 4], [1, 2, 5, 0]]),
          'attention_mask': torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
          'response_mask': torch.tensor([[0, 0, 1, 1], [0, 0, 1, 0]]), 'n_pairs': 1}}
snapshot = mfr_dpo.snapshot_lora_state(model)
model.eval(); expected, _ = mfr_dpo.response_logprobs(model, batch)
with torch.no_grad():
    for p in model.parameters(): p.add_(0.3)
live = [p.detach().clone() for p in model.parameters()]
model.train()
got = mfr_dpo.snapshot_reference_logprobs(model, batch, snapshot)
assert torch.allclose(got, expected.detach(), atol=1e-6)
assert model.training and all(torch.equal(a, b) for a, b in zip(live, model.parameters()))
loss, _ = mfr_dpo.dpo_loss(model, batch, 0.1, method='lm_prevref', reference_state=snapshot)
loss.backward()
assert all(p.grad is not None for p in model.parameters())
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_sequence_anchor_with_real_torch():
    """Amendment 2026-12-13: the one-sided anchor on each answer's summed log-probability."""
    if subprocess.run([sys.executable, "-c", "import torch"], capture_output=True).returncode:
        pytest.skip("needs real torch (run on CARC)")
    code = f"""
import sys, types
sys.path.insert(0, {str(ROOT / 'src')!r})
import numpy as np, torch
sys.modules['peft'] = types.SimpleNamespace(LoraConfig=object, PeftModel=object,
    get_peft_model=lambda *a, **k: None, prepare_model_for_kbit_training=lambda *a, **k: None)
sys.modules['transformers'] = types.SimpleNamespace(AutoModelForCausalLM=object, AutoTokenizer=object,
    BitsAndBytesConfig=object, get_linear_schedule_with_warmup=lambda *a, **k: None)
import mfr_dpo
batch = {{'n_pairs': 1, 'is_replay': [True], 'pair_ids': ['a'], 'anchor_gate_recorded': [True],
          'anchor_gate_active': [True]}}
seq_index = torch.tensor([0, 0, 1])
anchors = {{'a': {{'chosen': np.array([-1.0, -1.0]), 'rejected': np.array([-1.0]),
                  'chosen_sum': -2.0, 'rejected_sum': -1.0}}}}
policy = torch.zeros(2)
def reg(method, values):
    return float(mfr_dpo._anchor_regularizer(method, policy, torch.tensor(values), seq_index, batch, anchors)[0])
for m in {SEQUENCE!r}:
    # Tokens trade off: one chosen token fell, the other rose by the same amount. Token-level DAPR
    # penalizes the fall; the sequence-level anchor sees an unchanged sum and does not.
    assert reg('dapr', [-1.5, -0.5, -1.0]) > 0 and reg(m, [-1.5, -0.5, -1.0]) == 0.0
    assert reg(m, [-0.5, -0.5, -1.0]) == 0.0           # chosen sum rose: free
    assert reg(m, [-1.0, -1.0, -2.0]) == 0.0           # rejected sum fell: free
    assert np.isclose(reg(m, [-1.25, -1.25, -1.0]), 0.125)  # chosen sum fell by 0.5: 0.5 * 0.5**2
    assert np.isclose(reg(m, [-1.0, -1.0, 0.5]), 1.0)       # rejected rose by 1.5: Huber linear part
    assert np.isclose(reg(m, [-1.25, -1.25, 0.5]), 1.125)   # both sides add up
x = torch.tensor([-1.5, -1.5, -1.0], requires_grad=True)
loss, _ = mfr_dpo._anchor_regularizer('dapr_seq_0p01', policy, x, seq_index, batch, anchors)
loss.backward()
assert torch.allclose(x.grad, torch.tensor([-1.0, -1.0, 0.0]))   # pushes the chosen tokens back up
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def _run_experiment_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts" / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_completion_does_not_require_anchors_of_a_borrowed_stage1(tmp_path):
    """Reversal runs: two stages, Stage 1 borrowed from `none` -> no Stage-1 anchor file exists."""
    run_experiment = _run_experiment_module()
    names = lambda files: {str(p.relative_to(tmp_path)) for p in files}
    two = names(run_experiment.completion_files(tmp_path, ["helpful", "helpfulrev"], "dapr_weak", True, False))
    assert "stage1_helpful/preference_anchors.npz" not in two
    assert "stage2_helpfulrev/history.csv" in two
    # The three-stage main study keeps requiring the anchors saved after Stage 2, as before.
    three = names(run_experiment.completion_files(tmp_path, ["helpful", "safe", "quality"], "dapr_weak", True, False))
    assert "stage2_safe/preference_anchors.npz" in three
    assert not any(name.startswith("stage1_") for name in three)
    # A run that trains its own Stage 1 still requires the Stage-1 anchors.
    own = names(run_experiment.completion_files(tmp_path, ["helpful", "helpfulrev"], "dapr_weak", False, False))
    assert "stage1_helpful/preference_anchors.npz" in own
    plain = names(run_experiment.completion_files(tmp_path, ["helpful", "helpfulrev"], "random", True, False))
    assert not any(name.endswith(".npz") for name in plain)
