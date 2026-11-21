"""The game's rules for a replayed season: chip windows and the free-transfer economy.

A replay can be played under two sets of rules, and each answers a different question.

``current`` plays every past season under 2026-27's rules: two of each chip (one per half),
up to five banked transfers, a Wildcard or Free Hit that keeps the balance. This is the right
test for *tuning* the planner, because those are the rules it will play under. A window that
ends at gameweek 38 runs to the season's last gameweek, which matters only for 2019-20, whose
gameweeks after the Covid break are numbered 39 to 47.

``season`` plays each season under the rules it had, so its total can be set beside real
managers' totals. Sources, checked November 2026 (Premier League and Fantasy Football Scout
announcements for each season):

- Free transfers: two could be banked until 2023-24, five from 2024-25. Until 2023-24 a
  Wildcard or Free Hit lost the saved transfers; from 2024-25 they are kept.
- Wildcards: the first was playable up to a deadline around New Year, which fell in GW21
  (2017-18), GW20 (2018-19, 2019-20, 2021-22, 2023-24), GW16 (2020-21, a late start; 2022-23,
  the World Cup) and GW19 (2024-25, 2025-26). The second was available from the next week.
  2018-19's cut-off is inferred from the date (the deadline of 29 December), not quoted.
- Free Hit, Bench Boost and Triple Captain: one each for the season until 2024-25, plus a
  second Free Hit from GW20 in 2021-22 (given for the Covid postponements). From 2025-26, two
  of every chip: the first set by the GW19 deadline, the second from GW20.
- Free weeks: unlimited free transfers before the 2019-20 restart (GW30+, numbered 39 here)
  and before 2022-23 GW17, after the World Cup (no Wildcard that week).
- Top-ups: 2025-26 GW16, every manager raised to five free transfers ahead of AFCON.

Not modelled: 2024-25's Assistant Manager chip, 2025-26's ban on Free Hits in both GW19 and
GW20, and the rule that a 2019-20 Free Hit in GW30+ returned the pre-break squad.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..optimise import milp

RULES = ("current", "season")
CURRENT_SEASON_RULES = "2026-27"


@dataclass(frozen=True, slots=True)
class SeasonRules:
    season: str
    mode: str
    windows: milp.ChipWindows
    transfers: milp.TransferRules = field(default_factory=milp.TransferRules)


# First Wildcard's last gameweek, per season; the second runs from the next one, except in
# 2022-23, whose GW17 allowed no Wildcard.
_FIRST_WILDCARD_LAST = {
    "2017-18": 21,
    "2018-19": 20,
    "2019-20": 20,
    "2020-21": 16,
    "2021-22": 20,
    "2022-23": 16,
    "2023-24": 20,
    "2024-25": 19,
    "2025-26": 19,
}
_SECOND_WILDCARD_FIRST = {"2022-23": 18}
_FREE_WEEKS = {"2019-20": frozenset({39}), "2022-23": frozenset({17})}
_TOP_UPS = {"2025-26": ((16, 5),)}
_TWO_SETS = {"2025-26"}
_EXTRA_FREE_HIT_FROM = {"2021-22": 20}
_FIVE_BANKED_FROM = "2024-25"


def season_windows(season: str, last_gw: int) -> milp.ChipWindows:
    """The chip windows a past season had, in its own gameweek numbering."""
    if season not in _FIRST_WILDCARD_LAST:
        raise ValueError(f"no recorded rules for {season}")
    first_last = _FIRST_WILDCARD_LAST[season]
    second_first = _SECOND_WILDCARD_FIRST.get(season, first_last + 1)
    windows: dict[str, list[tuple[int, int]]] = {
        "wildcard": [(2, first_last), (second_first, last_gw)]
    }
    if season in _TWO_SETS:
        windows["freehit"] = [(2, first_last), (first_last + 1, last_gw)]
        windows["bboost"] = [(1, first_last), (first_last + 1, last_gw)]
        windows["3xc"] = [(1, first_last), (first_last + 1, last_gw)]
    else:
        windows["freehit"] = [(2, last_gw)]
        windows["bboost"] = [(1, last_gw)]
        windows["3xc"] = [(1, last_gw)]
        if season in _EXTRA_FREE_HIT_FROM:
            windows["freehit"].append((_EXTRA_FREE_HIT_FROM[season], last_gw))
    return milp.ChipWindows(windows=windows)


def season_transfers(season: str) -> milp.TransferRules:
    """The free-transfer economy a past season had."""
    five = season >= _FIVE_BANKED_FROM
    return milp.TransferRules(
        max_banked=milp.MAX_BANKED_TRANSFERS if five else 2,
        chip_keeps_banked=five,
        free_weeks=_FREE_WEEKS.get(season, frozenset()),
        top_ups=_TOP_UPS.get(season, ()),
    )


def stretch(windows: milp.ChipWindows, last_gw: int) -> milp.ChipWindows:
    """Windows that end at gameweek 38 run to ``last_gw`` instead (2019-20's 39-47)."""
    return milp.ChipWindows(
        windows={
            chip: [(start, last_gw if stop == 38 else stop) for start, stop in spans]
            for chip, spans in windows.windows.items()
        }
    )


def rules_for(con, season: str, mode: str, calendar: list[int]) -> SeasonRules:
    """The rules a replay of ``season`` plays under."""
    if mode not in RULES:
        raise ValueError(f"rules must be one of {RULES}, not {mode!r}")
    last_gw = max(calendar)
    if mode == "season" and season != CURRENT_SEASON_RULES:
        return SeasonRules(
            season=season,
            mode=mode,
            windows=season_windows(season, last_gw),
            transfers=season_transfers(season),
        )
    windows = milp.ChipWindows.from_warehouse(con, CURRENT_SEASON_RULES)
    return SeasonRules(season=season, mode=mode, windows=stretch(windows, last_gw))
