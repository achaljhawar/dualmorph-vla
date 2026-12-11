"""Typed run configuration: illegal experiment configs cannot be constructed (01 §7.1).

Interface constants were measured on Day 0 (reports/day0.md); tests pin them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Embodiment = Literal["franka", "aloha"]
Routing = Literal["frozen", "coupled", "expert_first"]
Topology = Literal["specialist", "unified_shared_expert", "unified_sep_expert"]

CHUNK_SECONDS: Final = 0.8
MAX_VIEWS: Final = 3


@dataclass(frozen=True)
class EmbodimentSpec:
    name: str
    benchmark: str
    state_dim: int
    action_dim: int
    action_kind: str
    camera_keys: tuple[str, ...]
    image_hw: tuple[int, int]  # dataset frame size; evaluators must render at exactly this size
    image_transform: str  # applied to a live sim render to match dataset frames
    image_codec: str  # how stored frames must be decoded to get RGB
    control_hz: float  # rate of one dataset frame / one policy action

    @property
    def horizon(self) -> int:
        return round(CHUNK_SECONDS * self.control_hz)

    @property
    def n_views(self) -> int:
        return len(self.camera_keys)


# Day-0 verified 2026-12-08. LIBERO: info.json says fps 10, but a frame is one 20 Hz env step.
# RoboTwin: save_freq 15 at a 250 Hz sim step; action(t) == qpos(t+1).
EMBODIMENTS: Final[dict[str, EmbodimentSpec]] = {
    "franka": EmbodimentSpec(
        name="franka",
        benchmark="libero",
        state_dim=8,
        action_dim=7,
        action_kind="eef_delta_pose+gripper",
        camera_keys=("observation.images.image", "observation.images.image2"),
        image_hw=(256, 256),
        image_transform="rot180",
        image_codec="standard",
        control_hz=20.0,
    ),
    "aloha": EmbodimentSpec(
        name="aloha",
        benchmark="robotwin2",
        state_dim=14,
        action_dim=14,
        action_kind="joint_pos_next",
        camera_keys=("head_camera", "left_camera", "right_camera"),
        image_hw=(240, 320),
        image_transform="identity",
        # Day 0: all 16 tasks are legacy bitstreams (cv2.imencode on RGB). PIL/ffmpeg decode them
        # with red/blue swapped; decode with RoboTwin data/decode_image_bit.py (cv2.imdecode).
        image_codec="robotwin_bitstream",
        control_hz=250.0 / 15.0,
    ),
}
H_MAX: Final = max(s.horizon for s in EMBODIMENTS.values())

# 01a §3 (fixed 2026-12-09): the expert reads the first 16 of SmolVLM2's 32 text layers.
N_VLM_LAYERS: Final = 16
MAX_INSTRUCTION_TOKENS: Final = 48  # SmolVLA's tokenizer_max_length
# Gold Standard (01a §3, 2026-12-10): Franka (LIBERO) instructions are <= 21 tokens across all
# 1,585 train episodes; static 24 + 2 views = 152 prefix tokens (vs 240 for ALOHA, mathematically identical).
MAX_INSTRUCTION_TOKENS_BY_EMB: Final[dict[Embodiment, int]] = {"franka": 24, "aloha": 48}

_REPO = Path(__file__).resolve().parents[2]
DATA_ROOTS: Final = {"franka": _REPO / "data/libero_hfvla", "aloha": _REPO / "data/robotwin/extracted"}
FEATURE_ROOT: Final = _REPO / "data/features"
# Spark re-renders of the held-out RoboTwin episodes, for the render-gap check (01a §6).
SPARK_FEATURE_ROOT: Final = _REPO / "data/features_spark"
# Training-split frames per embodiment (held-out episodes excluded). Pinned so --dry-run can check
# stratification without reading the data; tests/test_data_contracts.py checks them against TrainingSet.
N_TRAIN_FRAMES: Final = {"franka": 256177, "aloha": 167800}

# RoboTwin task set (01a §3): the 16 tasks closest to 60% Pi0-Easy (RoboTwin 2.0, Table 10), after
# the 2026-12-09 Spark-feasibility amendment (expert rate on the Spark >= 0.75x x86, replay works).
ROBOTWIN_TASKS: Final = (
    "move_can_pot",
    "press_stapler",
    "click_alarmclock",
    "pick_dual_bottles",
    "put_bottles_dustbin",
    "place_empty_cup",
    "move_playingcard_away",
    "put_object_cabinet",
    "rotate_qrcode",
    "handover_block",
    "click_bell",
    "beat_block_hammer",
    "stack_blocks_two",
    "place_can_basket",
    "open_microwave",
    "place_burger_fries",
)
# Out of the main score (01a §6): after 60 training steps, a policy passed each at least 7 times in 10.
ROBOTWIN_CHANCE_TASKS: Final = (
    "open_microwave",
    "press_stapler",
    "click_alarmclock",
    "click_bell",
    "move_playingcard_away",
)
ROBOTWIN_EVAL_TASKS: Final = tuple(t for t in ROBOTWIN_TASKS if t not in ROBOTWIN_CHANCE_TASKS)
# Failed Spark feasibility on Day 0 (reports/day0.md); never add them back without a new survey.
ROBOTWIN_INFEASIBLE_ON_SPARK: Final = ("stack_bowls_three", "dump_bin_bigbin")

# Evaluator render settings (Day 0). SAPIEN's bundled OIDN CUDA module has no sm_121 code, so
# RoboTwin's default "oidn" denoiser silently fails on GB10 and leaves ray-tracing noise
# (frame-0 MAE vs dataset: head 4.4, wrist 6.7). OptiX ships with the driver: head 1.1, wrist 3.5.
ROBOTWIN_RT_DENOISER: Final = "optix"
# Gold Standard (01a §3/§6/§7, 2026-12-10): 16 spp passes RENDER_PARITY_MAE at path_depth=8;
# 30 fixed paired episodes/task widens n=5 Holm MDE by +0.64 pts; finer pilot grid 5k..30k.
ROBOTWIN_RT_SPP: Final = 16
EVAL_EPISODES_PER_TASK: Final = 30
# Closed-loop LIBERO tasks (01a §6): Long and Goal, less saturated than Spatial and Object.
LIBERO_EVAL_SUITES: Final = ("libero_goal", "libero_10")
LIBERO_TASKS_PER_SUITE: Final = 10
OPEN_LOOP_DRAWS: Final = 8  # fixed noise draws per held-out frame (01a §6)
OPEN_LOOP_EVERY: Final = 4  # every 4th held-out frame: neighbours are 1/20 s apart and say the same thing
PILOT_CHECKPOINTS: Final[tuple[int, ...]] = (5000, 7500, 10000, 15000, 20000)
# Frame-0 render-parity tolerances (mean abs error, 0-255 RGB), set from Day-0 measurements.
RENDER_PARITY_MAE: Final = {"aloha": {"head": 2.0, "wrist": 4.5}}


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class OptimConfig(_Frozen):
    lr_vlm: float = Field(default=1e-5, gt=0)
    lr_expert: float = Field(default=1e-4, gt=0)
    warmup_frac: float = Field(default=0.05, ge=0, lt=1)
    clip_norm: float = Field(default=1.0, gt=0)  # applied per param group
    weight_decay: float = Field(default=0.0, ge=0)
    # cosine anneals to 0 by the last step; only the overfit test uses it (production is warmup + constant).
    schedule: Literal["constant", "cosine"] = "constant"


class TrainConfig(_Frozen):
    name: str
    routing: Routing
    topology: Topology
    embodiments: tuple[Embodiment, ...]
    seed: int = Field(ge=0)
    steps: int = Field(gt=0)
    batch_per_embodiment: int = Field(default=32, gt=0)
    expert_first_frac: float | None = None
    ef_ramp_steps: int = Field(default=500, ge=0)
    diag_every: int = Field(default=200, gt=0)
    checkpoints: tuple[int, ...] = ()  # extra save steps (the final step is always saved)
    optim: OptimConfig = OptimConfig()
    # torch.compile the loss on CUDA (1.68x per step on the GB10, 2026-12-09); CPU runs stay eager.
    compile: bool = True

    @model_validator(mode="after")
    def _check(self) -> TrainConfig:
        if any(not 0 < c < self.steps for c in self.checkpoints):
            raise ValueError("checkpoints must lie strictly between 0 and steps")
        if len(set(self.embodiments)) != len(self.embodiments):
            raise ValueError("embodiments must be unique")
        if self.topology == "specialist":
            if len(self.embodiments) != 1:
                raise ValueError("specialist runs train exactly one embodiment")
        elif tuple(sorted(self.embodiments)) != ("aloha", "franka"):
            raise ValueError(f"{self.topology} trains both embodiments: ('franka', 'aloha')")
        if self.routing == "expert_first":
            if self.expert_first_frac is None or not 0 < self.expert_first_frac < 1:
                raise ValueError("expert_first needs expert_first_frac in (0, 1)")
            if self.switch_step + self.ef_ramp_steps > self.steps:
                raise ValueError("expert-first switch + LR ramp must end before the last step")
        elif self.expert_first_frac is not None:
            raise ValueError("expert_first_frac is only valid with routing='expert_first'")
        return self

    @property
    def switch_step(self) -> int:
        assert self.expert_first_frac is not None
        return round(self.expert_first_frac * self.steps)

    def samples_seen(self, e: Embodiment) -> int:
        return self.steps * self.batch_per_embodiment if e in self.embodiments else 0

    def config_hash(self) -> str:
        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))


# Fields that must be identical between a unified run and its paired specialists (01a §5).
MATCHED_FIELDS: Final = (
    "routing",
    "seed",
    "steps",
    "batch_per_embodiment",
    "expert_first_frac",
    "ef_ramp_steps",
    "optim",
)


def assert_matched_design(unified: TrainConfig, specialist: TrainConfig) -> None:
    """A specialist is a valid pair for a unified run only if every optimisation knob matches."""
    if unified.topology == "specialist" or specialist.topology != "specialist":
        raise ValueError("expects (unified, specialist)")
    (e,) = specialist.embodiments
    bad = [f for f in MATCHED_FIELDS if getattr(unified, f) != getattr(specialist, f)]
    if bad:
        raise ValueError(f"unified/specialist mismatch on {bad}: fix the config, do not compare these runs")
    if unified.samples_seen(e) != specialist.samples_seen(e):
        raise ValueError(
            f"{e}: unified sees {unified.samples_seen(e)} samples, specialist {specialist.samples_seen(e)}"
        )
