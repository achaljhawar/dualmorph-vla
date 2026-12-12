"""Re-record tests/golden/robotwin_phase2_frames.json: frame and state hashes at every chunk boundary of
recorded demos, made by the Phase-2 simulator server (5fe03b7, before the free optimizations) with
only the camera near-plane fix (ROBOTWIN_CAMERA_NEAR) added. test_simulator_frames_match_the_phase2_server
then checks that today's optimized server still renders exactly what that server renders.
  .venv/bin/python tools/record_robotwin_frames_golden.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from dualmorph.config import EMBODIMENTS, ROBOTWIN_CAMERA_NEAR
from dualmorph.data.episodes import ROBOTWIN_SETTING, read_episode
from dualmorph.eval import robotwin

ROOT = Path(__file__).resolve().parents[1]
PHASE2 = "5fe03b7"
EPISODES = ("open_microwave/0", "move_can_pot/0", "click_bell/0", "beat_block_hammer/1")
NEAR = """
    for _cam in (env.cameras.left_camera, env.cameras.right_camera, *env.cameras.static_camera_list):
        _cam.set_near(float(os.environ["RT_NEAR"]))
"""


def phase2_server(dest: Path) -> Path:
    src = subprocess.run(["git", "show", f"{PHASE2}:tools/robotwin_sim_server.py"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout  # fmt: skip
    src = src.replace("TOOLS = Path(__file__).resolve().parent", f'TOOLS = Path("{ROOT}/tools")')
    anchor = '            env.set_instruction(instruction=m["instruction"])\n'
    assert src.count(anchor) == 1, "the Phase-2 server changed shape"
    src = src.replace(anchor, anchor + NEAR.replace("\n    ", "\n            "))
    if "import os" not in src:
        src = src.replace("import sys\n", "import os\nimport sys\n", 1)
    out = dest / "robotwin_sim_server_phase2_near.py"
    out.write_text(src)
    return out


def main() -> None:
    cams = EMBODIMENTS["aloha"].camera_keys
    data = ROOT / "data/robotwin/extracted"
    with tempfile.TemporaryDirectory() as tmp:
        server = phase2_server(Path(tmp))
        command = robotwin.RoboTwinSim._command

        def phase2(self, address):
            c = command(self, address)
            return c.replace(f"{ROOT}/tools/robotwin_sim_server.py", str(server))

        robotwin.RoboTwinSim._command = phase2  # type: ignore[method-assign]
        frames = {}
        with robotwin.RoboTwinSim(spp=32) as sim:
            for name in EPISODES:
                task, k = name.split("/")
                seed = int((data / task / ROBOTWIN_SETTING / "seed.txt").read_text().split()[int(k)])
                actions = read_episode("aloha", data, task, f"episode{k}").actions
                got, m = [], sim.reset(task, seed, int(k), "x")
                for i in range(0, len(actions) + 13, 13):
                    stack = np.stack([m[c] for c in cams])
                    got.append(hashlib.sha256(stack.tobytes() + m["state"].tobytes()).hexdigest()[:16])
                    if m["done"] or i >= len(actions):
                        break
                    m = sim.step(actions[i : i + 13])
                frames[name] = got
                print(name, len(got), flush=True)
    made_by = (f"{PHASE2} tools/robotwin_sim_server.py + camera near plane {ROBOTWIN_CAMERA_NEAR} m, 32 spp, "
               "recorded demo actions in chunks of 13 (tools/record_robotwin_frames_golden.py)")  # fmt: skip
    out = ROOT / "tests/golden/robotwin_phase2_frames.json"
    out.write_text(json.dumps({"made_by": made_by, "frames": frames}, indent=1) + "\n")


if __name__ == "__main__":
    main()
