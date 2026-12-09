"""01 §7.6 runtime guards in the training loop (CPU, no data)."""

import numpy as np
import pytest
import torch

from dualmorph.train import NonfiniteGuard, dashboard_scalars


def test_nonfinite_guard_dumps_the_first_bad_step_not_the_check_step(tmp_path):
    g = NonfiniteGuard("cpu")
    ok = {"loss": torch.tensor(1.0)}
    g.update(0, ok, {"franka": np.array([0, 1])})
    g.check(tmp_path)  # all finite so far
    g.update(1, {"loss": torch.tensor(float("nan"))}, {"franka": np.array([7, 8])})
    g.update(2, {"loss": torch.tensor(float("inf"))}, {"franka": np.array([9, 9])})
    g.update(3, ok, {"franka": np.array([2, 3])})
    with pytest.raises(FloatingPointError, match="step 1"):
        g.check(tmp_path)
    dump = torch.load(tmp_path / "nonfinite_1.pt", weights_only=False)
    assert dump["step"] == 1 and dump["indices"]["franka"].tolist() == [7, 8]
    assert not (tmp_path / "nonfinite_2.pt").exists()


def test_dashboard_gets_scalars_and_per_layer_series_only():
    # log.jsonl keeps every record whole; the Trackio mirror gets one number per key.
    rec = {
        "step": 200, "loss": 0.5, "clip_frac_vlm": 0.25,
        "h4_cross": [1.0, -2.0], "h4_sqnorm_franka": [[3.0, 4.0], [5.0, 6.0]],
        "init_hashes": {"vlm": "abc"}, "git_sha": "deadbeef", "dirty": False,
    }  # fmt: skip
    assert dashboard_scalars(rec) == {
        "loss": 0.5, "clip_frac_vlm": 0.25,
        "h4_cross/l00": 1.0, "h4_cross/l01": -2.0,
        "h4_sqnorm_franka/b1/l00": 3.0, "h4_sqnorm_franka/b1/l01": 4.0,
        "h4_sqnorm_franka/b2/l00": 5.0, "h4_sqnorm_franka/b2/l01": 6.0,
    }  # fmt: skip
