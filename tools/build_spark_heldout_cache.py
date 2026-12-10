"""Render-gap check, step 1 (01a §6): re-render every held-out RoboTwin episode on the Spark and cache
its frames' features next to the dataset's. Resumable; ~15 GPU-minutes.
  .venv/bin/python tools/build_spark_heldout_cache.py
Writes data/features_spark/aloha/<task>/<episode>.npy (same layout and key as data/features, frames
0..n-1 of the replay) for episodes whose recorded qpos replays to success, and
data/features_spark/aloha/replays.json: {"<task>/<episode>": {"success": bool, "frames": n}} for all.
"""

from __future__ import annotations

import json
import time

from dualmorph.config import DATA_ROOTS, SPARK_FEATURE_ROOT
from dualmorph.data.episodes import ROBOTWIN_SETTING, list_episodes, read_episode
from dualmorph.data.features import encode_views, write_episode
from dualmorph.data.splits import split_episodes
from dualmorph.eval.render_gap import rerender, spark_feature_key
from dualmorph.eval.robotwin import RoboTwinSim
from dualmorph.models.vision import FrozenVision


def main() -> None:
    data = DATA_ROOTS["aloha"]
    out = SPARK_FEATURE_ROOT / "aloha"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "replays.json"
    done = json.loads(log.read_text()) if log.exists() else {}
    heldout = split_episodes(list_episodes("aloha", data)).heldout
    enc = FrozenVision("cuda")
    t0 = time.time()
    with RoboTwinSim() as sim:
        for task in sorted(heldout):
            seeds = [int(s) for s in (data / task / ROBOTWIN_SETTING / "seed.txt").read_text().split()]
            for episode_id in heldout[task]:
                name = f"{task}/{episode_id}"
                if name in done:
                    continue
                ep = read_episode("aloha", data, task, episode_id)
                r = rerender(sim, task, episode_id, seeds[int(episode_id.removeprefix("episode"))], ep.actions)
                if r.success:
                    feats = encode_views(r.frames, enc.encode, batch=128)
                    write_episode(SPARK_FEATURE_ROOT, "aloha", task, episode_id, feats, spark_feature_key())
                done[name] = {"success": r.success, "frames": len(r.frames)}
                log.write_text(json.dumps(done, indent=1) + "\n")
                print(f"{name}: success={r.success} frames={len(r.frames)} ({time.time() - t0:.0f}s)", flush=True)
    ok = sum(v["success"] for v in done.values())
    print(f"{ok}/{len(done)} held-out episodes replay to success", flush=True)


if __name__ == "__main__":
    main()
