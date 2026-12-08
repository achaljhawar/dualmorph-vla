"""01 §7.3 invariant tests: they guard the research claim. CPU, tiny model, both embodiments.

Each starts as a strict xfail and flips to passing when its phase lands (Phase 0 rule).
"""

import pytest

from tests._todo import pending, todo

ROUTINGS = ["frozen", "coupled", "expert_first"]


@todo("Phase 2", "#1 embodiment parameter isolation")
@pytest.mark.parametrize("routing", ROUTINGS)
def test_01_embodiment_param_isolation(routing):
    pending("franka-only batch: nonzero grad on franka prompt/stems, exactly zero on aloha; and vice versa")


@todo("Phase 2", "#2 time mask on targets and inputs")
def test_02_time_mask_targets_and_inputs():
    pending("padded steps get zero grad; noising padded targets/inputs leaves loss and valid outputs bit-identical")


@todo("Phase 2", "#3 loss normalization")
def test_03_loss_normalization():
    pending("per-sample loss = mean over valid (t x d); equal per-entry error gives equal loss across embodiments")


@todo("Phase 2", "#4 frozen means no VLM gradient")
def test_04_frozen_no_vlm_grad():
    pending("routing=frozen: every VLM param .grad is None; expert grad nonzero")


@todo("Phase 2", "#5 coupled means nonzero VLM gradient")
def test_05_coupled_vlm_grad():
    pending("routing=coupled: nonzero grad in every VLM layer feeding the KV cache")


@todo("Phase 2", "#6 expert-first schedule")
def test_06_expert_first_schedule():
    pending("no optimizer state for VLM before switch; ramp LR at switch, +1, +250, +500; expert LR == coupled")


@todo("Phase 2", "#7 forward equivalence across routings")
def test_07_forward_equivalence():
    pending("same weights and seed: identical forward output in all routing modes")


@todo("Phase 2", "#8 prefix invariance and KV-cache parity")
def test_08_prefix_invariance_kv_parity():
    pending("KV cache independent of noisy actions/tau/state; cached == uncached expert outputs")


@todo("Phase 2", "#9 view-mask isolation")
def test_09_view_mask_isolation():
    pending("noising franka's masked third view leaves KV cache and outputs bit-identical")


@todo("Phase 2", "#10 ODE sanity")
def test_10_ode_sanity():
    pending("10 Euler steps of the true velocity A1 - A0 recover A1 to 1e-6")


@todo("Phase 1", "#11 normalization round trip")
def test_11_normalization_roundtrip():
    pending("denorm(norm(a)) ~= a; q99 - q01 clamped >= eps; gripper and q01 == q99 handled")


@todo("Phase 2", "#12 param groups and LRs")
def test_12_param_groups():
    pending("every param except SigLIP + projector in exactly one group; those two requires_grad=False")


@todo("Phase 2", "#13 init identity and seed pairing")
def test_13_init_identity_seed_pairing():
    pending("init hashes equal across routings; U-sep experts == specialists; data order + noise streams paired")


@todo("Phase 2", "#14 separate-expert isolation")
def test_14_separate_expert_isolation():
    pending("U-sep: franka batch gives zero grad on every aloha expert param; VLM is the only shared module")
