"""Held-out split (01 §7.5): 5% of episodes per task, identical in every condition and seed."""

from dualmorph.data.splits import split_episodes


def episodes(n: int, prefix: str = "ep") -> list[str]:
    return [f"{prefix}{i}" for i in range(n)]


def test_holds_out_five_percent_per_task_rounded_up_and_at_least_one():
    s = split_episodes({"a": episodes(42), "b": episodes(50), "c": episodes(10)})
    assert {t: len(v) for t, v in s.heldout.items()} == {"a": 3, "b": 3, "c": 1}


def test_split_is_independent_of_listing_order():
    eps = episodes(42)
    assert split_episodes({"a": eps}) == split_episodes({"a": eps[::-1]})


def test_train_and_heldout_partition_every_task():
    tasks = {"a": episodes(42), "b": episodes(7, "x")}
    s = split_episodes(tasks)
    for t, eps in tasks.items():
        assert set(s.train[t]) | set(s.heldout[t]) == set(eps)
        assert not set(s.train[t]) & set(s.heldout[t])


def test_fingerprint_identifies_the_split():
    a = split_episodes({"a": episodes(42)})
    assert a.fingerprint() == split_episodes({"a": episodes(42)[::-1]}).fingerprint()
    assert a.fingerprint() != split_episodes({"a": episodes(43)}).fingerprint()
