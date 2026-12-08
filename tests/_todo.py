"""Placeholder marker: a guardrail whose implementation lands in a later phase.

strict=True + raises=NotImplementedError: the test must fail with NotImplementedError until the
feature exists; any other error is a real failure, and an unexpected pass fails the suite (so the
marker has to be removed the moment the invariant holds).
"""

import pytest


def todo(phase: str, what: str):
    return pytest.mark.xfail(raises=NotImplementedError, strict=True, reason=f"{phase}: {what}")


def pending(what: str) -> None:
    raise NotImplementedError(what)
