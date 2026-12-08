"""01 §7.4 golden and overfit tests."""

import pytest

from tests._todo import pending, todo


@todo("Phase 2", "golden loss snapshot")
def test_golden_loss():
    pending("fixed seed + 4-sample batch reproduce stored step-0 and step-10 loss to 1e-5 (fp32 CPU)")


@pytest.mark.slow
@todo("Phase 2", "single-episode overfit")
def test_overfit_one_episode():
    pending("ODE-integrated chunk within L2 < 1e-3 of ground truth (normalized) within N steps")
