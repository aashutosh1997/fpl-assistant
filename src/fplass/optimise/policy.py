"""The planner's knobs, shared by the live advisor and the ten-season replay.

Every constant here was once typed into a function signature. Now it is a field on one object
that both `fpl plan` and `fpl backtest manager` read, so the replay judges exactly the planner
the advisor runs, and a value that earns its place in the replay changes the live plan by
changing one default.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import logging

import pandas as pd

from ..paths import MEASURED_CHIP_GAINS
from . import chips as chips_module
from . import milp

log = logging.getLogger(__name__)

# Weeks beyond the planning horizon whose projection feeds the terminal value.
TERMINAL_WEEKS = 4


@dataclass(slots=True)
class PolicyConfig:
    """The knobs of the planner, so a replay can measure what each is worth."""

    horizon: int = 8
    bench_weight: float = milp.DEFAULT_BENCH_WEIGHT
    banked_transfer_value: float = milp.DEFAULT_BANKED_TRANSFER_VALUE
    # Each further banked transfer is worth this fraction of the one before: the j-th held is
    # priced at banked_transfer_value * decay**(j-1) a week, and 1.0 is a flat price. 0.75 is
    # the default since 19 Dec 2026, chosen for how it plays, not for points. On panel.5 with
    # the fixed rules it holds 2.8 transfers on average (the elite pool 2.5, flat 4.4) and makes
    # two or more moves in 39% of weeks (elite 25%, flat 10%). It scores 12 points a season less
    # than flat (SE 29; about 3 against 2021-22's idle-machine run), within the noise. With
    # hits priced at the game's four it took 19 a season, where the elite take almost none;
    # hit_price below closes that gap. 0.5 and 0.25 lost 29 and 59.
    banked_transfer_decay: float = 0.75
    terminal_beta: float = 0.0  # share of the projection beyond the horizon credited at its end
    terminal_bank_value: float = 0.0  # points per 0.1m left in the bank at the horizon's end
    # Weight of each planned week relative to the one before (milp.solve). 1.0 weighs the eight
    # weeks alike. The elite managers' buys follow next week's projection far more closely than
    # the eight-week sum (`fpl study persona`), so this tests leaning on the near term: on
    # panel.5, 0.85 lost 30 points a season (SE 27) and 0.7 lost 37 (SE 45). Not adopted.
    horizon_decay: float = 1.0
    # What the plan charges itself per hit; the game always deducts four. Above four, the plan
    # waits for a free transfer unless a move clears the higher bar, as the elite managers do.
    # 8 is the default since 19 Dec 2026, chosen for how it plays. On panel.5 with decay 0.75 it
    # took 2.7 hits a season (four: 18.6; the elite pool: 0.3) and still made two or more moves
    # in 29% of weeks, for +21 points a season over four (SE 42) and +9 over the flat price
    # (SE 33), within the noise. 6 took 7.7 hits for -10 (SE 28).
    hit_price: float = 8.0
    chip_floors: dict[str, float] | None = None  # None: the roadmap's defaults
    # "floors": flat floors. "continuation": the measured expected-best-later thresholds from a
    # chip-gains file (see `fpl backtest chips`), fitted with the replayed season left out.
    # Continuation is the default: replayed over nine seasons it scored 43 points a season more
    # than the floors (seven seasons of nine up), because a flat floor leaves chips unplayed
    # while the rule plays each by the end of its window for what it is then worth.
    chip_rule: str = "continuation"
    chip_gains: str | None = str(MEASURED_CHIP_GAINS)
    wildcard_candidates: int = 1
    # A backstop: the solver normally stops on the MIP gap first, so replays are load-independent
    # unless a hard solve runs into it. With eight workers on a 4+4-core M1, 2021-22's GW20
    # wildcard most likely did: that season took a different path from an idle-machine run.
    solver_time_limit: int = 90
    # The game's rules a replayed season is played under (see fplass.backtest.rules): "current"
    # (2026-27's, for tuning the planner) or "season" (its own, for comparing with real managers).
    rules: str = "current"
    # Lower a chip's floor for the weeks other held chips expiring with it will need, so two
    # chips held into a window's last week are not left to fight over it (chips.crowded_floor).
    # Without it the replay lost seven Triple Captains in nine seasons; with it none, for +1
    # point a season (SE 21): a defect fixed, not a gain measured.
    crowded_chips: bool = True

    @classmethod
    def parse(cls, spec: str | None) -> PolicyConfig:
        """``"bench_weight=0.3,terminal_beta=0.5"`` -> a config; chip floors as ``floor:3xc=8``."""
        config = cls()
        if not spec:
            return config
        floors: dict[str, float] = {}
        for part in spec.split(","):
            if not part.strip():
                continue
            key, raw = part.split("=", 1)
            key, raw = key.strip(), raw.strip()
            if ":" in key:
                chip = key.split(":", 1)[1]
                floors[chip] = float(raw)
                continue
            current = getattr(config, key)
            if isinstance(current, bool):
                setattr(config, key, raw.lower() in ("1", "true", "yes"))
            elif current is None:
                setattr(config, key, raw if key in ("chip_gains",) else float(raw))
            else:
                setattr(config, key, type(current)(raw))
        if floors:
            base = dict(chips_module.DEFAULT_MIN_GAIN)
            base.update(floors)
            config.chip_floors = base
        return config

    def solve_options(self) -> dict:
        return {
            "bench_weight": self.bench_weight,
            "banked_transfer_value": self.banked_transfer_value,
            "banked_transfer_values": self.banked_transfer_schedule(),
            "terminal_bank_value": self.terminal_bank_value,
            "horizon_decay": self.horizon_decay,
            "hit_cost": self.hit_price,
        }

    def banked_transfer_schedule(self) -> tuple[float, ...] | None:
        """The price of each banked transfer in turn, or None for the flat price."""
        if self.banked_transfer_decay == 1.0:
            return None
        return tuple(
            self.banked_transfer_value * self.banked_transfer_decay**j
            for j in range(milp.MAX_BANKED_TRANSFERS)
        )

    def tag(self) -> str:
        """A short label for output files: only the knobs that differ from the defaults."""
        default = PolicyConfig()
        parts = []
        for name in ("horizon", "bench_weight", "banked_transfer_value", "banked_transfer_decay",
                     "terminal_beta", "terminal_bank_value", "horizon_decay", "hit_price"):
            if getattr(self, name) != getattr(default, name):
                parts.append(f"{name}={getattr(self, name)}")
        if self.chip_floors:
            parts.append("floors=" + "-".join(f"{k}{v:g}" for k, v in sorted(self.chip_floors.items())))
        if self.chip_rule != "floors":
            parts.append(f"chips={self.chip_rule}")
        if self.rules != default.rules:
            parts.append(f"rules={self.rules}")
        if self.crowded_chips != default.crowded_chips:
            parts.append(f"crowded_chips={self.crowded_chips}")
        return ",".join(parts) or "default"

    def projection_horizon(self) -> int:
        """Gameweeks to project: the horizon, plus the weeks a terminal value reads."""
        return self.horizon + (TERMINAL_WEEKS if self.terminal_beta else 0)

    def thresholds(
        self, windows: milp.ChipWindows, season: str
    ) -> dict[str, float] | Callable[[str, int], float] | None:
        """The chip floor to hand the roadmap, for one season."""
        if self.chip_rule != "continuation":
            return self.chip_floors
        from ..options import chips as chip_options

        path = self.chip_gains
        if not path or not __import__("pathlib").Path(path).exists():
            log.warning(
                "chip gains file %s not found; chips fall back to flat floors", path
            )
            return self.chip_floors
        gains = pd.read_csv(path)
        return chip_options.ContinuationThresholds.from_gains(
            gains, windows, exclude_season=season, floors=self.chip_floors
        ).floor_for


def final_gameweek(con, season: str) -> int | None:
    """The season's last gameweek: transfers carried out of it are worth nothing to the plan."""
    row = con.execute("SELECT max(event) FROM fixtures WHERE season = ?", [season]).fetchone()
    return int(row[0]) if row and row[0] is not None else None


def split_horizon(
    expected: pd.DataFrame, config: PolicyConfig
) -> tuple[pd.DataFrame, pd.Series | None]:
    """The planning horizon, and the terminal value read from the weeks beyond it."""
    columns = list(expected.columns)
    inside = expected[columns[: config.horizon]]
    beyond = columns[config.horizon : config.horizon + TERMINAL_WEEKS]
    if config.terminal_beta and beyond:
        return inside, config.terminal_beta * expected[beyond].sum(axis=1)
    return inside, None
