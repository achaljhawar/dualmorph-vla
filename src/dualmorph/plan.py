"""The pre-registered matrix (01a §4, §8): which runs, in which order, under which names.

configs/plan.json holds the pilot's decisions. Committing it is the pre-registration."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal, get_args

from pydantic import Field

from dualmorph.config import (
    COOLDOWN_FRAC,
    EVAL_EPISODES_PER_TASK,
    Embodiment,
    OptimConfig,
    Routing,
    Topology,
    TrainConfig,
    _Frozen,
    assert_matched_design,
)

Arm = Literal["sf", "sa", "usep", "ushared"]
SPECIALIST: Final[dict[Embodiment, Arm]] = {"franka": "sf", "aloha": "sa"}
_ROUTING_ID: Final[dict[Routing, str]] = {"coupled": "cp", "expert_first": "ef", "frozen": "fz"}
_ARMS: Final[dict[Arm, tuple[Topology, tuple[Embodiment, ...]]]] = {
    "sf": ("specialist", ("franka",)),
    "sa": ("specialist", ("aloha",)),
    "usep": ("unified_sep_expert", ("franka", "aloha")),
    "ushared": ("unified_shared_expert", ("franka", "aloha")),
}
EXPERT_FIRST_FRAC: Final = 0.2


class Plan(_Frozen):
    """What the pilot decides (steps, euler_steps, e_star), plus the constants fixed before it."""

    steps: int = Field(gt=0)  # N: constant-rate steps; each run adds a cool-down of round(cooldown_frac x N)
    euler_steps: Literal[4, 10]
    e_star: Embodiment  # H1-dir: the body predicted to lose more
    horizon_limited: bool = False  # the pilot found no plateau, so steps is the cap
    exploratory: bool = True  # U-shared and FZ runs; the budget rule drops them above 15k steps
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    extra_seeds: tuple[int, ...] = (5, 6, 7, 8, 9)  # coupled block only, if H1 is inconclusive on `seeds`
    warmup_steps: int = 1500  # as in the 30k pilot, so an N-step run matches its step-N checkpoint
    cooldown_frac: float = COOLDOWN_FRAC  # as the pilot's branches, so a run matches the pilot's cooled N
    ef_ramp_steps: int = 500
    batch_per_embodiment: int = 32
    diag_every: int = 200
    episodes_per_task: int = EVAL_EPISODES_PER_TASK

    @classmethod
    def load(cls, path: Path) -> Plan:
        return cls.model_validate_json(path.read_text())

    @property
    def cooldown_steps(self) -> int:
        return round(self.cooldown_frac * self.steps)

    @property
    def total_steps(self) -> int:
        """Where every run of the matrix ends, and the checkpoint that is evaluated."""
        return self.steps + self.cooldown_steps

    def extended(self) -> Plan:
        """This plan with the extra seeds among its seeds."""
        return self.model_copy(update={"seeds": (*self.seeds, *self.extra_seeds), "extra_seeds": ()})

    def name(self, routing: Routing, arm: Arm, seed: int) -> str:
        return f"{_ROUTING_ID[routing]}_{arm}_s{seed}"

    def config(self, routing: Routing, arm: Arm, seed: int) -> TrainConfig:
        topology, embodiments = _ARMS[arm]
        ef = routing == "expert_first"
        return TrainConfig(
            name=self.name(routing, arm, seed),
            routing=routing,
            topology=topology,
            embodiments=embodiments,
            seed=seed,
            steps=self.total_steps,
            cooldown_steps=self.cooldown_steps,
            batch_per_embodiment=self.batch_per_embodiment,
            expert_first_frac=EXPERT_FIRST_FRAC if ef else None,
            ef_ramp_steps=self.ef_ramp_steps,
            diag_every=self.diag_every,
            optim=OptimConfig(warmup_frac=self.warmup_steps / self.total_steps),
        )

    def primary(self, routing: Routing, embodiments: Sequence[Embodiment]) -> list[TrainConfig]:
        """U-sep and the specialists of `embodiments`, for every seed. Seed by seed, so that an interrupted
        matrix holds complete pairs."""
        out = []
        for seed in self.seeds:
            unified = self.config(routing, "usep", seed)
            specialists = [self.config(routing, SPECIALIST[e], seed) for e in embodiments]
            for s in specialists:
                assert_matched_design(unified, s)
            out += [*specialists, unified]
        return out

    def coupled_block(self) -> list[TrainConfig]:
        """H1, H1-dir, H4. Always run, and run first."""
        return self.primary("coupled", get_args(Embodiment))

    def expert_first_block(self, interference: Sequence[Embodiment]) -> list[TrainConfig]:
        """H2 is tested only for the embodiments where H1 found interference (01a §5), so those are the
        only ones it is run for. None: the block is skipped."""
        return self.primary("expert_first", interference) if interference else []

    def exploratory_block(self) -> list[TrainConfig]:
        if not self.exploratory:
            return []
        return [self.config("coupled", "ushared", s) for s in self.seeds[:3]] + [
            self.config("frozen", arm, self.seeds[0]) for arm in ("sf", "sa", "ushared")
        ]
