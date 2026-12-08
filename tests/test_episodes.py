"""Episode readers (dualmorph.data.episodes): raw datasets -> aligned (state, actions, frames)."""

import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dualmorph.data.episodes import list_episodes, read_episode

CAMS = ("head", "left", "right")


def _robotwin_episode(root: Path, task: str, k: int, qpos: np.ndarray, seen=("do it",)) -> None:
    d = root / task / "aloha-agilex_clean_50"
    (d / "data").mkdir(parents=True, exist_ok=True)
    (d / "instructions").mkdir(exist_ok=True)
    with h5py.File(d / "data" / f"episode{k}.hdf5", "w") as f:
        f["joint_action/vector"] = qpos
        for c in CAMS:
            f[f"observation/{c}_camera/rgb"] = np.array([f"{c}{t}".encode() for t in range(len(qpos))])
    (d / "instructions" / f"episode{k}.json").write_text(json.dumps({"seen": list(seen), "unseen": ["x"]}))


def test_robotwin_action_at_t_is_qpos_at_t_plus_1(tmp_path):
    # Day 0: RoboTwin stores qpos per frame; the action taken at frame t is the next frame's qpos.
    qpos = np.arange(4 * 14, dtype=np.float64).reshape(4, 14)
    _robotwin_episode(tmp_path, "click_bell", 0, qpos)

    ep = read_episode("aloha", tmp_path, "click_bell", "episode0")

    np.testing.assert_array_equal(ep.state, qpos[:3])
    np.testing.assert_array_equal(ep.actions, qpos[1:])
    assert ep.frames["head_camera"] == [b"head0", b"head1", b"head2"]  # the last frame has no next action
    assert ep.state.dtype == ep.actions.dtype == np.float32


def _libero_dataset(
    root: Path,
    episodes=(("open the drawer", 2), ("put the bowl on the plate", 3)),
    per_file: int | None = None,
    img_bytes=lambda cam, e, t: f"{cam}{e}.{t}".encode(),
) -> None:
    """LeRobot v3 layout as downloaded from HuggingFaceVLA/libero.

    episodes: (task, length) per episode index. per_file: episodes per data file (default: all in one).
    Like the real download, the data was re-sharded after meta was written: meta's file_index stays 0,
    and the "index" column restarts at 0 in every file.
    """
    starts = np.cumsum([0] + [n for _, n in episodes])
    img = lambda cam, e, t: {"bytes": img_bytes(cam, e, t), "path": None}  # noqa: E731
    (root / "data/chunk-000").mkdir(parents=True)
    per_file = per_file or len(episodes)
    for f, first in enumerate(range(0, len(episodes), per_file)):
        rows = [(e, t) for e in range(first, min(first + per_file, len(episodes))) for t in range(episodes[e][1])]
        pq.write_table(
            pa.table(
                {
                    "observation.images.image": [img("a", e, t) for e, t in rows],
                    "observation.images.image2": [img("w", e, t) for e, t in rows],
                    "observation.state": [[10.0 * e + t] * 8 for e, t in rows],
                    "action": [[100.0 * e + t] * 7 for e, t in rows],
                    "frame_index": [t for _, t in rows],
                    "episode_index": [e for e, _ in rows],
                    "index": list(range(len(rows))),
                }
            ),
            root / f"data/chunk-000/file-{f:03d}.parquet",
        )
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    n_ep = len(episodes)
    pq.write_table(
        pa.table(
            {
                "episode_index": list(range(n_ep)),
                "data/chunk_index": [0] * n_ep,
                "data/file_index": [0] * n_ep,
                "dataset_from_index": starts[:-1].tolist(),
                "dataset_to_index": starts[1:].tolist(),
                "tasks": [[task] for task, _ in episodes],
                "length": [n for _, n in episodes],
            }
        ),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )


def test_libero_reads_one_episode_from_a_shared_file(tmp_path):
    _libero_dataset(tmp_path)

    ep = read_episode("franka", tmp_path, "put the bowl on the plate", "1")

    np.testing.assert_array_equal(ep.state[:, 0], [10.0, 11.0, 12.0])
    np.testing.assert_array_equal(ep.actions[:, 0], [100.0, 101.0, 102.0])  # LIBERO stores actions aligned
    assert ep.frames["observation.images.image"] == [b"a1.0", b"a1.1", b"a1.2"]
    assert ep.frames["observation.images.image2"] == [b"w1.0", b"w1.1", b"w1.2"]
    assert ep.instructions == ("put the bowl on the plate",)
    assert ep.state.shape == (3, 8) and ep.actions.shape == (3, 7)


def test_robotwin_lists_only_the_pinned_task_set(tmp_path):
    q = np.zeros((3, 14))
    for k in (0, 1):
        _robotwin_episode(tmp_path, "click_bell", k, q)
    _robotwin_episode(tmp_path, "stack_bowls_three", 0, q)  # on disk, dropped by the Day-0 amendment

    assert list_episodes("aloha", tmp_path) == {"click_bell": ("episode0", "episode1")}


def test_libero_groups_episodes_by_task(tmp_path):
    _libero_dataset(tmp_path)

    assert list_episodes("franka", tmp_path) == {"open the drawer": ("0",), "put the bowl on the plate": ("1",)}


def test_libero_finds_episodes_in_resharded_files_despite_stale_meta(tmp_path):
    # Day-1 finding: the download's meta points to 69 data files, there are 377; file_index is stale.
    _libero_dataset(tmp_path, per_file=1)  # episode 1 lives in file-001, meta says file-000

    ep = read_episode("franka", tmp_path, "put the bowl on the plate", "1")

    np.testing.assert_array_equal(ep.state[:, 0], [10.0, 11.0, 12.0])
