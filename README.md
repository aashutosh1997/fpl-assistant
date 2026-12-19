# FPL 2026/27 expert

Simulates the rest of the Fantasy Premier League season and optimises transfers, captaincy and
chip timing against it — for winning mini-leagues, not just for scoring points.

## What it does

- **Simulates** every remaining fixture with a Dixon-Coles team model, a three-class minutes model
  and empirical-Bayes per-90 rates, producing joint samples of every player's points.
- **Optimises** squads, transfers, hits and chips together over an eight-gameweek horizon with a
  mixed-integer program, respecting the 50% sell-on fee and free-transfer banking.
- **Times chips** across the whole remaining season, so an eight-week horizon cannot burn them.
- **Targets your mini-leagues** by simulating rivals on the same random draws and maximising the
  number you finish above — which makes differentials emerge when you are behind and the template
  when you are ahead, without a risk dial to guess.
- **Ranks the alternatives instead of dictating one.** Each run solves a pool of plans that each
  make a different move this week, with the weeks after re-planned freely, and ranks them with
  their spread of outcomes and their robustness: how often each is still the best when the
  projections move as much as they have between deadlines in nine replayed seasons. Rolling is
  always listed, and so is the planner's own pick when the league ranking disagrees with it.
- **Tracks prices** hourly and decides buy-now versus wait-for-team-news using the optimiser's own
  shadow price on budget.
- **Replays ten seasons** to validate itself: every deadline of the completed seasons is projected
  again with only what was knowable at it, and the planner plays each season through and is
  scored the way the game scores it. Every constant in the planner is measured against that.
- **Reads the order book.** What eleven million managers did before a deadline predicts who then
  fails to appear; ten seasons of their transfers stand in for the availability news history never
  recorded, and the same signal is read live.

## Quick start

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"

python -m fplass.cli ingest history     # eleven seasons, ~1 min
python -m fplass.cli ingest current     # live prices, fixtures, chips, scoring rules
python -m fplass.cli ingest preseason   # friendlies: the best predictor of GW1 minutes

python -m fplass.cli plan --entry <YOUR_TEAM_ID> --league <LEAGUE_ID>
python -m fplass.cli squad --budget 100          # best squad from scratch
python -m fplass.cli prices status

# after each gameweek
python -m fplass.cli ingest gameweek 1
python -m fplass.cli calibrate                   # score past projections, refit the model

# the ten-season replay (hours, not minutes; run detached)
python -m fplass.cli backtest panel --workers 4    # as-of projections for every past deadline
python -m fplass.cli backtest score                # the pipeline's accuracy, season by horizon
python -m fplass.cli backtest manager --workers 4  # play each season with the planner, in points
python -m fplass.cli backtest manager --panel-version panel.5 --workers 9 --config rules=season
                                                   # ...under each season's own chips and transfers
python -m fplass.cli backtest options              # what a transfer, the bank and the bench are worth
python -m fplass.cli backtest chips                # chip timing: floors vs continuation vs hindsight
python -m fplass.cli backtest revisions            # how far projections move week to week
python -m fplass.cli backtest tails --workers 8    # are the chances of returns and hauls right
python -m fplass.cli backtest ownership            # does the crowd's ownership sharpen the projection
python -m fplass.cli backtest odds --workers 9     # does the betting market know the goals better
python -m fplass.cli study gap                     # the planner against real managers, by rank
python -m fplass.cli study signal                  # do top managers' holdings predict model misses
python -m fplass.cli study persona --add 3054      # follow a manager; the elite style, predicted
```

Your team id is the number in your `fantasy.premierleague.com/entry/<ID>/` URL. Everything uses
public endpoints; no login is needed or stored.

In Claude Code, the `/fpl` skill wraps all of this conversationally.

## The price logger

`.github/workflows/prices.yml` snapshots FPL's price fields every 20 minutes around the daily
00:00 UK price change and hourly otherwise, committing to `data/snapshots/prices/`. The commits
are the time series.

This needs a GitHub repo to run in. Push this repo, and the workflow starts on its own schedule.

## Why the numbers should be believed

The scoring engine recomputes `total_points` from raw events for **all 253,509 player-gameweeks
across ten complete seasons and matches FPL exactly** — including position-specific goal values,
the 60-minute clean-sheet rule, the 10/12 defensive-contribution thresholds and bonus tie handling.
Every projection is that function applied to simulated events, so it is the foundation worth
checking, and `pytest` checks it.

Other components are validated where they can be:

| Component | Validation |
|---|---|
| Scoring engine | Exact on 253,509 historical rows **and on GW1 2026/27 live** |
| Bonus allocation | Exact on 29,747 rows including ties |
| Team strength | Cross-validated; GW1 predicted 28.4 goals vs 30 actual, 5.2 clean sheets vs 6 |
| Player ranking | GW1 top-30 by projection scored 2.05x the league average |
| DEFCON reconstruction | Identity verified exactly against 2025-26 actuals |
| Minutes model | Brier skill 0.51–0.59 one week ahead in every replayed season (see below) |
| **Whole pipeline, replayed** | **Nine seasons, 2.2 million as-of projections: one-week Spearman 0.67–0.72, top-30 lift 3.2–4.5x** |

### What gameweek 1 taught us

The first real test was humbling: the model's own squad would have scored **34 against a 48
average**. The failure was concentrated entirely in minutes at the start of a season — Brier skill
was **0.251 in GW1 against 0.485 in backtest**, because the base model is trained on within-season
sequences and August has no current-season form to read.

Two signals fixed most of it, neither of which the base model can carry:

| Predicting GW1 60+ minutes | Brier (5-fold CV) |
|---|---|
| Base model | 0.1704 |
| + preseason friendly minutes | 0.1281 |
| + ownership | 0.1491 |
| **+ both** | **0.1161** |

Preseason had every one of the big misses right: Joao Pedro played 80 minutes a game across four
friendlies (model: 0.69, actual: 90 minutes and 11 points); Kinsky 67.5 (model: 0.08, actual: 90);
Dubravka 22.5 (model: 0.93, actual: 0).

These feed a **recalibration layer** (`features/adjust.py`) fitted on the season being played rather
than on history, so it improves every week and does nothing at all when there is nothing to
calibrate against. Re-running GW1 with it, the model's squad scores **42 instead of 34** — though
that number is in-sample, and GW2 is the honest test.

### The ten-season replay

The live table above scores one honest prediction a week. `fpl backtest panel` replays every
deadline of the nine completed seasons since 2017-18 the same way — team strength fitted on
results before the gameweek's first kickoff, the minutes model with the season held out, rates
cut at the gameweek, the player pool, clubs and prices as they stood that week — and stores the
projection for the next twelve gameweeks. Scored against what happened:

| Weeks ahead | Spearman (EP vs points) | Top-30 lift | Minutes Brier | Minutes skill |
|---|---|---|---|---|
| 0 (the deadline's week) | 0.69 | 3.7x | 0.097 | 0.55 |
| 1 | 0.64 | 3.5x | 0.118 | 0.45 |
| 3 | 0.60 | 3.3x | 0.141 | 0.35 |
| 7 | 0.55 | 3.1x | 0.162 | 0.25 |
| 11 | 0.52 | 3.0x | 0.176 | 0.19 |

Every season sits within a few hundredths of those means, and the live 2026/27 gameweeks land in
the same range (GW2: 0.64 and 3.9x), which is the point: the replay is an honest stand-in for
the live model. The first attempt was not — a query that kept "every season but this one"
quietly included the *future* seasons in a replay, and the minutes model showed no skill on any
replayed season but the last. That leak is now pinned by a test that compares serving-path and
training-path features player by player.

`fpl backtest manager` then plays each season with the planner exactly as `fpl plan` runs it:
chip roadmap, transfer solve, lineup, captain, executed at the deadline's real prices with the
sell-on fee, and scored with the game's automatic substitutions, vice-captain and chip rules.
Its season totals are the number every change to the planner is judged by.

| Season | Planner (flat chip floors) | Opening squad held all season | Hits taken |
|---|---|---|---|
| 2017-18 | 2,230 | 1,490 | 27 |
| 2018-19 | 2,156 | 1,905 | 20 |
| 2019-20 | 2,078 | 1,923 | 13 |
| 2020-21 | 2,247 | 1,427 | 37 |
| 2021-22 | 2,233 | 2,307 | 52 |
| 2022-23 | 2,251 | 1,589 | 23 |
| 2023-24 | 2,312 | 1,718 | 21 |
| 2024-25 | 2,324 | 2,054 | 14 |
| 2025-26 | 2,000 | 1,528 | 17 |
| **mean** | **2,203** | **1,771** | **25** |

The planner is blind to injury news except through the order book, has no rivals to play
against, and never chases a price rise, so this is a floor on what the live advisor sees. It
still beats the opening squad by 430 points a season and lands in the range of a good human
season. The hits column is the first thing the replay put a number on: 25 a season, a hundred
points, which the option values below are the measured answer to.

Two protocol details decide whether such numbers can be compared at all, and both were learned
the hard way. The solver stops on a proven 0.5% MIP gap rather than a clock, because a clock
makes the plan depend on how busy the machine is (the same replay run four seasons at a time
and eight at a time were not comparable). And the noise floor is real: two baselines that differ
only in solver path differ by ±80 points in a season, so over nine seasons a variant has to move
the mean by about 55 points before it counts.

### What the replay measured

Every constant the planner used to carry by assertion now has a number from the replay
(`fpl backtest options`, `chips`, `revisions`), and the live report prints the ones that matter
for the week:

| Quantity | Was | Measured |
|---|---|---|
| Bench place, as a share of a starting place | 0.12 | **0.18** — substitutes delivered 18% of what the plan expected of the bench, every season between 0.13 and 0.24 |
| A banked transfer, one week ahead | 0.25 pts | up to **3.5 pts**: the second-best swap next week is worth 8.7 projected points on average, so the hit it saves is usually the full four. An upper bound — the same projected gains are what buy the 25 hits a season |
| 0.1m / 0.5m / 1.0m in the bank | 0 | **0.31 / 1.56 / 2.73 pts** of improvement in next week's best swap |
| A likely starter collapsing to a likely absentee by the next deadline | — | **4.0%** of weeks; a nailed player's remaining-horizon projection moves by 14–19% a week, a fringe player's by 50–100% |
| Availability news arriving in the final week | 24% | **7%** (38% of flags land in the last two days), from the hourly snapshots |
| Chip timing | flat floors | **the continuation rule**: play a chip when its gain beats the expected best later gain for the weeks left, and at the window's end for whatever it is worth. Replayed, +43 points a season over the floors (seven seasons of nine up), because the floors left Bench Boosts and Free Hits unplayed |

Which of those replace the live constants is decided the same way — the variant replayed over
the nine seasons, paired season by season against the flat-floor baseline above (2,203):

| Variant | Points a season | vs baseline | Seasons up | Hits a season | Verdict |
|---|---|---|---|---|---|
| Banked transfer worth 2.0 | 2,234 | +31 (SE 28) | 5 of 9 | 3 | adopted: the same points with 22 fewer hits |
| Continuation-rule chips | 2,246 | +43 (SE 21) | 7 of 9 | 24 | adopted: the floors left chips unplayed |
| Terminal value 0.5 | 2,230 | +26 (SE 25) | 6 of 9 | 23 | not adopted: see the last row |
| Bench place 0.20 (on continuation) | 2,242 | −4 vs 2,246 (SE 23) | 4 of 9 | 25 | measured, not adopted |
| Banked 2.0 + continuation | 2,262 | +59 (SE 24) | 7 of 9 | 3 | **the new default** |
| Banked 2.0 + continuation + terminal 0.5 | 2,214 | −48 vs the default (SE 24) | 3 of 9 | 4 | not adopted |

The noise floor is 55 points; only the combination clears it outright, but every piece of it
is positive on its own and the hits fall from 25 a season to 3. A manager who scores the same
with a fifth of the hits is a better manager, and a plan that stops recommending them is easier
to follow. The terminal value helped alone and hurt on top of the new default (three seasons
of nine up), so the horizon keeps its cliff for now; with a banked transfer priced properly the
two-, four-, six- and ten-week plans for the live squad already agree on the first move, which
was the symptom it was meant to cure.

### What the engine got wrong, found after gameweek 5

Scoring GW3–5 against the stored projections, and the panel against ten seasons, showed the
simulator under-projecting total points by 14–30% in every season. Most of it was one bug: every
keeper and defender was charged his team's goals conceded whether or not he played, so a player
who never came on projected at about −1 a week and a quarter of all projections were negative.
Charging goals conceded only while a player is on the pitch, which is FPL's rule, then exposed
the errors it had been offsetting. Each is now measured on the previous completed season rather
than set by hand:

| | Was | Now |
|---|---|---|
| Goals conceded | the whole match, for everyone on the team | only while on the pitch, thinned by minutes played |
| Minutes within a class | uniform over 60–90 and 1–59 | measured per position: keepers play all ninety in 99.6% of their 60+ appearances, defenders 88%, midfielders 62%, forwards 54%; outfield cameos average 21–23 minutes |
| Team goals carrying an FPL assist | 65% | 86–90%, in every season since 2016 |
| Own goals | credited to a player | 3–4% of team goals, credited to no one |
| Saves against goals conceded | 0.6 + 0.4 a goal (averaging 1.15) | the measured line, about 2.6 + 0.1–0.3 a goal, scaled to average one |

The goals-conceded fix on its own over-projected starting defenders by half a point a week: with
uniform minutes a simulated defender left early and kept clean sheets for goals conceded after
he went. Across the nine replayed seasons, one week ahead:

| | Before | Goals conceded alone | All five |
|---|---|---|---|
| Actual points ÷ projected | 1.20 | 1.01 | 1.03 |
| Negative projections | 23.5% | 0 | 0 |
| Spearman, mean of seasons | 0.672 | 0.683 | 0.686 |
| Starters' bias a week, GK / DEF / MID / FWD | +0.28 / −0.04 / +0.14 / +0.15 | −0.05 / −0.46 / +0.10 / +0.17 | +0.16 / −0.21 / +0.01 / +0.12 |

Spearman rose in every season one week ahead, and at every horizon on average (0.50 to 0.52 at
eleven weeks). Defenders are still projected about 0.2 a week high, most likely through their
share of the team's goals and assists, which six gameweeks of components cannot settle; that is
the next measurement.

Replayed with the default planner, the chip thresholds re-measured on the new projections, the
fixed engine scores **2,209 a season against 2,262** on the old one: −54 (SE 32), up in two
seasons of nine. The largest piece is captaincy, 18 points a season: captains moved from
forwards (30% of weeks to 24%) towards defenders and keepers (5% to 7%), consistent with the
defender bias above. Hits rose from 3 a season to 5, plausibly because the banked transfer's two
points were tuned on projections that ran 20% low. By the rule the rest of this README follows, that is not
an improvement. It is live anyway, as a deliberate choice: the projections are more accurate on
every measure the replay can score, the loss sits at the noise floor, and its causes are named.
The live chip thresholds (`data/measured/chip_gains.csv`) are the ones re-measured on the new
projections, and the next replay (the defender allocation, and the planner re-tuned on the new
scale) is judged against this 2,209.

A second error lived only in the live path. FPL's `chance_of_playing_next_round` describes the
next gameweek, but it was applied to every gameweek of the horizon: Cole Palmer, flagged 75%
before GW6 after five straight starts, projected at a 48–62% chance of an hour all the way to
GW13, and the plan sold him for a hit. A doubt now caps the next gameweek only, and an absence
with a date in the news ("Expected back 11 Oct") lifts on that date; without one the player
stays out for the horizon.

### The second pass, component by component

`fpl backtest components` replays every fourth deadline of the nine seasons and sets each
position's simulated points against FPL's, one scoring component at a time, which is where the
totals had been hiding offsetting errors. It found three more, each now measured on the
previous completed season rather than set:

| | Was | Now |
|---|---|---|
| Cameos per team-match | 3.0 | measured: 3.2–3.5 until 2022, 4.6–4.9 since the five-substitute rule, when a third of them were missing (34 simulated midfield cameos a gameweek against 53) |
| Expected stats before FPL published them | 2022-23 gameweeks 1–15 stored as 0.0, read as a drought of chances | unobserved |
| xG and xA in the goal and assist rates | blended raw, 0.75 | converted into FPL units per position first (defenders score 0.76–0.93 FPL goals per xG; forwards earn 2.1 FPL assists per xA, everyone else 1.1–1.4), then blended 0.8 and 0.6, the weights with the lowest out-of-sample deviance over 2023-26 |

The raw blend is what tilted captaincy: it gave defenders' assists four-tenths too much weight
relative to forwards'. In the xG era defenders' goals and assists went from 1.19 and 1.18 of
actual to 1.03 and 1.05, forwards' assists from 0.77 to 0.92, and actual points over projected
to 1.007. The planner was then re-tuned on the corrected scale, replaying three prices for a
banked transfer through one pool:

| panel.5 | Points a season | Hits a season | Captain points |
|---|---|---|---|
| Banked transfer 2.0 | 2,235 | 6.4 | 290 |
| **Banked transfer 3.0** | **2,275** | 3.3 | 308 |
| Banked transfer 4.0 | 2,243 | 0.3 | 297 |

Three beats two by 40 a season (SE 17), in seven seasons of nine and with half the hits, and is
the new default; four gives 32 of it back. Against the planner as it stood before any of this
(the first engine, banked 2.0, 2,262) the corrected engine with the re-tuned planner scores 13 a
season more (SE 23, up in three seasons of nine): level on points, with projections that are now
right in total and much closer by position. The engine changes of this pass alone, both on banked 2.0, are worth 26 a
season over the first pass (SE 27, six seasons of nine).

A flat price values a fifth banked transfer as highly as the first, so a declining one was tried
next (`banked_transfer_decay`): the first keeps its 3.0 and each further one is worth a fixed
fraction of the one before. Replayed against the flat 3.0 on the same pool (which reproduced its
2,275), every schedule lost:

| panel.5 | Points a season | Against flat | Hits a season | Weeks with 2+ moves | Rolls |
|---|---|---|---|---|---|
| **Flat 3.0** | **2,275** | | 3.3 | 16% | 18% |
| Decay 0.75 (3, 2.25, 1.7, 1.3, 0.9) | 2,227 | −48 (SE 25, up in 3 of 9) | 12.1 | 39% | 34% |
| Decay 0.5 (3, 1.5, 0.75, 0.4, 0.2) | 2,222 | −53 (SE 31, 3 of 9) | 21.7 | 49% | 30% |
| Decay 0.25 (3, 0.75, 0.2, 0.05, 0) | 2,206 | −69 (SE 37, 2 of 9) | 23.1 | 52% | 21% |

A cheaper stockpile is not spent more evenly. The first transfer still costs 3.0 to use, the
second much less, so the planner banks one and then moves two or three at once: under 0.75 the
single-move weeks fall from 197 to 81 of 298 and the weeks with a hit rise from 9 to 46. The flat
price is a brake on chasing projected gains that do not hold, and stays; the knob is left at 1.0.
This grid was played with the phantom transfers described below; the re-run on the fixed rules,
further down, narrows the losses without reversing them.

What is left of the defender bias is no longer the within-team split. Likely-starting defenders
play an hour less often than predicted (57.5% against a predicted 64% in the middle band, 80%
against 85% above it) while the other positions are calibrated, and the team model predicts
clean sheets about 6% too often. Those are the next measurements.

### The order book

`selected`, `transfers_in` and `transfers_out` exist for every historical player-gameweek and
were quarantined as post-hoc. The timing is the other way round: ownership change tracks the
same gameweek's net transfers at 0.89–0.97 in every season, so a gameweek's flow happened
*before* its deadline. Among established starters, the top decile of owners selling then failed
to appear 19.5% of the time against a 6.7% base rate; the top two percent 34.5%. A small layer on
the base minutes model — a logistic on its log-odds and the two flows — improves the held-out
Brier score in all ten seasons by 2–4.5%, with coefficients stable to two decimals across
seasons. It is applied to the deadline's own gameweek, in the replay and live.

### Who returns: the whole distribution, not just the mean

Mini-leagues are decided by who returns in a week, and every figure above is about means.
`fpl backtest tails` replays all 351 deadlines of the ten seasons again for the deadline week
alone, keeping each player's chance of every score, and checks them against 227,826
player-weeks. For likely starters (an hour at 50% or better):

| Predicted | P(6+) predicted | P(6+) observed | | P(10+) predicted | P(10+) observed |
|---|---|---|---|---|---|
| 2–5% | 3.9% | 4.4% | | 3.3% | 3.4% |
| 5–10% | 7.7% | 7.1% | | 7.0% | 6.3% |
| 10–15% | 12.5% | 12.3% | | 12.1% | 10.5% |
| 20–30% | 24.6% | 24.8% | | 23.7% | 24.5% |
| 30–40% | 34.2% | 34.4% | | 34.2% | 31.3% |
| 50–70% | 56.7% | 55.8% | | | |

- **The chances are right.** A return comes as often as the model says, within a point in
  every bin with data. Hauls are overstated by about a tenth in the 5–15% band.
- **The spread is right too.** The PIT deciles run 0.095–0.114, close to flat. The one lean is
  slightly more blanks than forecast: 3.6% of likely starters score below their P10 against
  2.8% forecast, the minutes bias already found for defenders. Scores above P90 come 7.9% of
  the time against 8.2%.
- **But a return is barely predictable beyond position.** The Brier skill over each position's
  base rate is 6–9% for a return and 2–6% for a haul. This is how much of a week is luck.
- **Captaincy on the ceiling does not help.** Among each deadline's fifteen best means, the
  captain by mean scored 7.35, by highest P(10+) 7.27 (−0.08, SE 0.12), by highest P90 7.41
  (+0.06, SE 0.10). The best of the fifteen scored 15.0 on average. That gap of 7.7 points a
  week is what no forecast of these inputs closes.

Given what it knows, the model is not missing who hauls: its odds of a haul are honest, and the
odds themselves are long. Ranking two moves 0.6 points apart is ranking a coin toss, which the
options table says through its robustness column. Whether it knows enough is the next section.

### Each season under its own rules

Until this pass the replay played every past season under 2026-27's rules. That is the right test
for tuning the planner, which will play under those rules, but not for setting its totals beside
real managers', and two of its rules were wrong. `fpl backtest manager` now takes
`--config rules=season` (`fplass/backtest/rules.py`, with sources), and the default is fixed:

- **A Wildcard or Free Hit week gained a free transfer in the replay and the planner.** In the
  game the balance is kept but does not grow that week; the live advisor already counted it that
  way from FPL's own history. The replay was handing out about seven transfers a season that do
  not exist.
- **2019-20 lost its second-half chips.** Its gameweeks after the Covid break are numbered 39–47,
  outside a window that ended at 38, so no chip could be played after GW29.

Under each season's own rules: two banked transfers until 2023-24 (five since), with a Wildcard
or Free Hit wiping them; one Free Hit, Bench Boost and Triple Captain until 2025-26 (plus 2021-22's
extra Free Hit); each season's first-Wildcard deadline; the free-transfer weeks of the 2019-20
restart and the 2022-23 World Cup break; and 2025-26's top-up to five for AFCON.

| panel.5, banked 3.0 | Points a season | Hits a season | vs the line above |
|---|---|---|---|
| 2026-27 rules, as before (phantom transfers) | 2,275 | 3.3 | |
| **2026-27 rules, fixed: the new baseline** | **2,245** | 1.7 | −30 (SE 20, up in 2 of 9) |
| Each season's own rules | 2,189 | 19.4 | −56 (SE 21, up in 2 of 9) |
| Each season's own rules, with the chip fix below | 2,193 | 18.8 | |

The planner pays for the rules it was tuned without: capped at two banked transfers, it takes 19
hits a season (78 points) against 1.7 (7 points).

**The banked price, re-run on the fixed rules, no longer separates two from three.** The table
above says three beats two by 40 a season (SE 17, seven seasons of nine). With the phantom
transfers gone:

| panel.5, 2026-27 rules fixed | Points a season | vs 3.0 | Hits a season |
|---|---|---|---|
| Banked transfer 2.0 | 2,239 | −6 (SE 29, up in 4 of 9) | 13.4 |
| **Banked transfer 3.0** | **2,245** | | 1.7 |
| Banked transfer 4.0 | 2,201 | −44 (SE 26, up in 3 of 9) | 3.7 |

Three stays the default because it takes a seventh of the hits for the same points, not because
it scores more. The learned policy was measured with the phantom transfers and has not been
re-run.

**The declining prices, re-run on the fixed rules: 0.75 draws level, and is now the default.**
Replayed on 19 December with every fix to date, the final-gameweek fix below included, beside
the elite pool's own 2026-27 (324 managers with four or more top-50k finishes in six seasons
and every week crawled; GW2–15, Wildcard and Free Hit weeks left out of the move counts):

| panel.5, 2026-27 rules fixed | Points a season | vs flat | Hits a season | Transfers held | Weeks at the cap | Rolls / one move / two or more | Weeks with a hit |
|---|---|---|---|---|---|---|---|
| Flat 3.0 | 2,261 | | 0.7 | 4.4 | 74% | 19% / 71% / 10% | 1% |
| **Decay 0.75: adopted** | **2,249** | −12 (SE 29, up in 3 of 9) | 18.6 | 2.8 | 14% | 36% / 25% / 39% | 24% |
| Decay 0.5 | 2,232 | −29 (SE 35, up in 6 of 9) | 23.0 | 1.9 | 2% | 33% / 21% / 46% | 34% |
| Decay 0.25 | 2,202 | −59 (SE 28, up in 1 of 9) | 28.2 | 1.4 | 0% | 22% / 24% / 55% | 44% |
| *The elite pool, GW2–15* | | | 0.3 | 2.4 | 5% | 44% / 31% / 25% | 1% |

The phantom transfers had inflated the losses (−48, −53 and −69 above) without reversing them.
Every declining price earns 50–60 raw points a season more than the flat one from its extra
moves, and the price decides how much of that goes back in hits: 74, 92 and 113 points a season,
against 3. 0.5 wins a little in six seasons and loses 185 and 222 in two (median +6).

0.75 became the default on 19 December for how it plays, not for points. It is level with the
flat price within the noise (−12 a season, SE 29, median season −2; about −3 against 2021-22's
idle-machine run, below), and it holds and spends the way the elite pool does, where the flat
price sat at the cap three weeks in four and made one move nearly every week. The banked
transfers the elite hold come from replaying each manager's transfers and hits under the rules,
which reproduces every hit FPL charged them. It does not match them on hits: the elite took a
hit in 1% of their weeks, and nine in ten took none at all, while 0.75 took one in 24% of the
replayed weeks. It spends like them but does not wait like them once its bank is empty. Under
each season's own rules it scores 2,194 against the flat price's 2,193 (+1, SE 24, up in 6 of
9), with 19.9 hits against 18.8. Every replay in this README before this one was played on the
flat price, and their trace files are now tagged `banked_transfer_decay=1.0`.

**A stiffer price on each hit, tested.** `hit_price` is what the plan charges itself for each
transfer beyond the free ones; the game still deducts four. Replayed on the 0.75 default the
same day (27 replays in one pool of eight, 99 minutes):

| panel.5, decay 0.75 | Points a season | vs 0.75 alone | vs flat | Hits a season | Transfers held | Weeks at the cap | Rolls / one move / two or more | Weeks with a hit |
|---|---|---|---|---|---|---|---|---|
| Hit priced at 4, the game's | 2,249 | | −12 (SE 29) | 18.6 | 2.8 | 14% | 36% / 25% / 39% | 24% |
| Hit priced at 6 | 2,238 | −10 (SE 28, up in 2 of 9) | −23 (SE 25) | 7.7 | 3.1 | 16% | 39% / 28% / 33% | 11% |
| **Hit priced at 8: the default** | **2,270** | +21 (SE 42, up in 6 of 9) | +9 (SE 33) | 2.7 | 3.1 | 13% | 35% / 36% / 29% | 5% |
| *The elite pool, GW2–15* | | | | 0.3 | 2.4 | 5% | 44% / 31% / 25% | 1% |

Priced at 8, the planner comes closest to the elite on every count: 2.7 hits a season rather
than 18.6, while still making two or more moves in three weeks of ten. Points do not separate
the three. 6 scores less than 4 and 8 more, an order no smooth effect would give, and single
seasons swing by over 200 points between prices (2023-24 lost 209 at 8, 2018-19 gained 231).
Eight became the default on 19 December for the same reason as 0.75: it plays like the elite,
and its points are within the noise. Earlier replays were played at four, and their trace files
now say `hit_price=4.0`.

Under each season's own rules, where seven of the nine seasons let a manager bank only two
transfers, the price matters more: the default scores 2,246 a season against 2,194 for 0.75
with hits at four (+52, SE 28, up in 5 of 9) and 2,193 for the flat price (+53, SE 27, up in 7
of 9), taking 4.0 hits a season against 19.9 and 18.8.

The elite's figures cover only GW2–15, and transfers pile up in the second half of a season,
so the fair comparison is the replay over the same weeks:

| GW2–15 only | Transfers held | Weeks at the cap | Rolls / one move / two or more | Transfers a week | Weeks with a hit |
|---|---|---|---|---|---|
| **The default: decay 0.75, hits at 8** | **2.6** | 9% | 44% / 33% / 22% | 0.93 | 10% |
| Decay 0.75, hits at 4 | 2.5 | 6% | 41% / 26% / 33% | 1.42 | 24% |
| Flat 3.0, hits at 4 | 3.7 | 49% | 39% / 55% / 6% | 0.71 | 2% |
| *The elite pool* | 2.4 | 5% | 44% / 31% / 25% | 0.88 | 1% |

Over the same weeks the default holds and spends almost exactly as the elite do. What remains
is hits early in the season, in one week in ten against their one in a hundred; from GW16 on
the replay takes one in 2% of weeks.

The flat run scores 11 a season more than the last replay of the default (2,250, 12 December):
+1.5 from the final-gameweek fix, and +86 in 2021-22, which split from the earlier replay at a
GW20 wildcard that both runs played with different squads. In the other eight seasons the two
runs match deadline for deadline until the last gameweek comes into the horizon. Replayed alone
on an idle machine, 2021-22 picks the earlier run's wildcard squad exactly, so the split came
from load, most likely a solve that finishes inside its 90-second limit on an idle machine but
not with eight workers on the M1's four fast and four slow cores. Taking the earlier run's 2,292
for 2021-22, the flat price leads 0.75 by about 3 points rather than 12; the conclusion is the
same. The 36 replays ran as one pool of eight processes in 2 h 27 min.

**The planner lost a chip in most seasons.** The continuation floors price holding a chip for a
better week later in its window, as if every later week were free for it. Only one chip can be
played a week, so a Bench Boost and a Triple Captain held into GW19 both saw a floor of nothing
there, the Boost took the week and the Captain was lost: seven Triple Captains in nine seasons.
`chips.crowded_floor` now reads each chip's floor as if the window were shorter by the weeks the
other held chips expiring with it will need. Every one of the eighteen Triple Captains is played,
for +1 point a season (SE 21, up in 5 of 9): about 0.8 of a Triple Captain recovered, worth
perhaps 6 points, which the replay cannot see through its noise. It is on by default as a defect
fixed, not a gain measured (`crowded_chips`; the default baseline is now 2,246).

**One season's total is noisy in a way no model change can fix.** The 2025-26 replays under 2026-27
rules and under 2025-26's own rules are identical until GW14, where the only difference (the AFCON
top-up two weeks later) changes one transfer. The paths never rejoin, and the totals end 170
points apart. Two planners that differ in a detail differ by about 60 points a season (SD of the
paired differences), so a single replayed season carries roughly ±40 points of path noise. This
season's paper manager moved from 496 to 538 after ten gameweeks on the transfer fix alone.

### Against real managers

`fpl study gap` sets the replayed planner (the "paper manager") beside real managers. For past
seasons it reads the final total and overall rank of every season in each crawled manager's
history: 67,456 managers, 20,000 to 66,000 records a season, reaching ranks 6–13M. From these it
builds each season's points-to-rank curve, and places the replay under that season's own rules
(with the chip fix above) on it.

| Season | Paper manager | Implied rank | Top 10k took | Top 100k | Top 1M | Behind top 10k |
|---|---|---|---|---|---|---|
| 2017-18 | 2,170 | 201k | 2,314 | 2,213 | 2,023 | −144 |
| 2018-19 | 2,219 | 210k | 2,385 | 2,269 | 2,082 | −166 |
| 2019-20 | 2,035 | 1.5M | 2,359 | 2,266 | 2,090 | −324 |
| 2020-21 | 2,239 | 665k | 2,492 | 2,392 | 2,187 | −253 |
| 2021-22 | 2,244 | 937k | 2,626 | 2,505 | 2,233 | −382 |
| 2022-23 | 2,319 | 1.3M | 2,606 | 2,528 | 2,355 | −287 |
| 2023-24 | 2,390 | 410k | 2,573 | 2,486 | 2,304 | −183 |
| 2024-25 | 2,565 | 28k | 2,599 | 2,512 | 2,347 | −34 |
| 2025-26 | 2,037 | 3.4M | 2,398 | 2,327 | 2,191 | −361 |

- **The paper manager's median finish is about 665k, 253 points short of the top 10k** (the
  planner of 19 December: decay 0.75, hits at 8). With the flat price and hits at four it was
  about 750k and 270 short. That is an ordinary good season, not an elite one, and with ±40
  points of path noise each season's rank is loose: 40 points near the top-1M line is worth
  hundreds of thousands of places. Its best season, 2024-25, came within 34 points of the top
  10k.
- **Every chip is played in every season**, now that held chips no longer compete for the last
  week of their window (above). Before that fix the 2019-20 Triple Captain went unplayed.

This season, after GW15 (the paper manager under 2026-27's fixed rules, the planner of 19
December):

| | Points | Captain | Bench left | Overall rank |
|---|---|---|---|---|
| Last season's top 10k (929 managers, weighted) | 964 | 111 | 149 | 82k (median) |
| Your mini-leagues | 849 | | 137 | 1.7M |
| You | 833 | | 139 | 3.1M |
| FPL average, every manager | 790 | | | 5.0M |
| **Paper manager** | **841** | **79** | 156 | **2.8M implied** |

GW16 had started when this was run, so the rank curve is built from the crawled managers alone,
without the deep pages of the overall standings; at GW10, with them, it returned the real rank
of a 603-point team exactly. Every week's picks were read for last season's top 50k, so the
cohort's captaincy is measured, not estimated.

- **Captaincy is 32 of the 123 points to last season's top 10k; the squad is the other 89.** The
  paper manager took no hits. It chose the cohort's most popular captain in 10 weeks of 15.
- **The squad gap is the elite knowing more than the projection, and it was all in the first ten
  weeks.** By the model's own numbers, the elevens each side fielded (captain included) were
  worth about the same; the elite's scored far more than that until GW10, then no more than the
  model's:

  | Model's expected → scored | GW1–5 | GW6–10 | GW11–15 | GW1–15 |
  |---|---|---|---|---|
  | Last season's top 10k (762 with every week's picks) | 267 → 371 | 257 → 329 | 259 → 262 | 784 → 963 (×1.23) |
  | Paper manager | 271 → 299 | 268 → 265 | 263 → 256 | 802 → 820 (×1.02) |

  Early in a season the model knows least: who has won a place, a new role, a new signing, set
  pieces. The top managers carry that in from pre-season; the model has to learn it from matches.
  Five weeks is a short run, so whether the gap stays closed needs the rest of the season.
- **Their transfers are no better than the model's.** For each sale a top manager made, outside
  Wildcard and Free Hit weeks, the player they bought scored 0.5 points more over four weeks
  than the model's own best replacement on the same budget (SE 1.7, 10,305 moves by last season's
  top 10k; `fpl study report`). The moves the model opposed and that worked were mostly players
  who beat their projection (6% of moves), news on the player sold (3.5%, the model cannot see
  flags in this replay) and minutes (1.4%).
- **Within one season, the players top managers hold beat the model.** For GW2–15, likely starters
  not flagged at the deadline, actual over projected by the share of last season's top 50k holding
  the player (`fpl study signal`):

  | Held by | Player-weeks | Actual ÷ projected | Weeks above one |
  |---|---|---|---|
  | none | 653 | 0.93 | 6 of 14 |
  | under 5% | 1,539 | 1.02 | 8 of 14 |
  | 5–20% | 279 | 1.15 | 10 of 14 |
  | 20% or more | 278 | **1.16** (weekly SE 0.08) | 9 of 14 |

  At GW10 the top band stood at 1.28, so the five weeks since have pulled it down, as the elevens
  above show. Flagged players are a separate story: projected at 297 points, they scored 117. The
  study panel cannot see flags; the live model can.
- **But the top managers' holdings do not sharpen the forecast.** Added to the projection one
  gameweek out at a time, they improve points RMSE by 0.0046 (SE 0.0075, better in 8 of 14
  weeks). The whole crowd's ownership does a little better (+0.008, SE 0.004, better in 10 of 14),
  the same small, steady signal the nine seasons show next.
- **Across nine seasons, the whole crowd's ownership carries the same information, smaller and
  steady.** Likely starters in every replayed deadline (68,000 player-weeks), by the share of all
  managers owning the player:

  | Owned by | <1% | 1–5% | 5–15% | 15–30% | 30%+ |
  |---|---|---|---|---|---|
  | Actual ÷ projected | 0.93 | 0.97 | 1.01 | 1.02 | **1.06** |

  The 30%+ band is above one in all nine seasons (mean 1.06, SE 0.02). It is not the model
  shrinking its best players: by the model's own expectation every band sits at 0.95–0.99, and
  within each band of expectation the least-owned score 7–10% below it and the most-owned 3–13%
  above.

**What this says.** The model's chances are honest given its inputs, it picks the captain the
top managers pick most weeks, and when they sell a player it buys as well as they do. What it
lacks is what managers know: who is fit, who is nailed, who is in form, and above all, early in
a season, who has won a place or a new role. That knowledge, not the planner's handling of
transfers, is the gap to the top 10k. Ownership tracks it, steadily over nine seasons; the next
section tests it, and the betting market, as inputs.

### Outside cues: the crowd's ownership and the betting market

The last section ends on what the model lacks: what managers know at the deadline. Two public
sources carry some of it, and each was tested the same way: does it improve the projection on
seasons it was not fitted on, and does the planner then score more?

**Ownership** (`fpl backtest ownership`). A multiplier per horizon, `ep * exp(b0 + b1 log share)`,
fitted on eight seasons and scored on the ninth against the projection rescaled the same way.

- **It improves the forecast in every season, by very little.** Next-week RMSE falls by 0.0015
  (SE 0.0003, nine seasons of nine) and Spearman rises by 0.0013 (eight of nine), at every horizon
  out to eight weeks. The fitted slope is the same in every fold (0.020–0.023: ten times the
  ownership, 5% more points), and it removes the bias by band: 0.93–1.06 before, 0.97–1.01 after.
- **It wins no points.** The planner replayed on the ownership-tilted panel (`panel.5own`, the
  tilt fitted without each season, the overall level unchanged): +4 a season (SE 30, up in 5 of
  9). Not adopted.

**Betting odds** (`fpl backtest odds`). football-data.co.uk's Premier League files carry the
bookmakers' average pre-match prices, collected on the Friday before a weekend round, so close to
the deadline. Each match's 1X2 and over/under 2.5 prices, with the margin removed, give two
expected-goals figures. They were set against the team model's, fitted at each gameweek's first
kickoff, on 6,838 team-matches over nine seasons:

| Mean log-likelihood per team-match | Goals scored | Clean sheet |
|---|---|---|
| Market over the team model | +0.0105 (SE 0.0016, 9 of 9 seasons) | +0.0050 (SE 0.0012, 8 of 9) |

- **The market knows the goals better, every season.** It adds 15% to the team model's skill over
  a plain home-and-away average. Fitted together, the blend puts 92% of its weight on the market:
  the model adds almost nothing once the odds are known.
- **Players' projections improve six times as much as ownership's.** The deadline week of every
  panel was simulated again with the market's goals (`panel.5mkt`, recalibrated on the other
  seasons): next-week RMSE falls by 0.0094 (SE 0.0012) and Spearman rises by 0.0053 (SE 0.0008),
  both in nine seasons of nine. Only the coming round moves; odds are not priced eight weeks out.
- **The planner scores +47 a season on it (SE 39, up in 6 of 9).** That is the largest gain of
  any change in this file, but at 1.2 SEs it is not proven: the per-season differences run from
  −139 to +211, path noise on a change that moves every week's decision.

**What this says.** The market prices the team news, rotation and form the model cannot see, and
it shows up both in the goals and in the players. Ownership carries a fainter copy of the same
information. Whether the market's edge is worth 47 points a season, or 10, or 80, a nine-season
replay of path totals cannot say; a test that pairs each decision at the same state, rather than
whole seasons, would have the power.

**Adopted for the coming round.** The forecast gain is unambiguous and the replay shows no harm,
so `fpl plan` now takes the coming round's expected goals from the market
(`fplass/features/market.py`): football-data.co.uk's `fixtures.csv`, fetched on every run, each
match's prices turned into two scoring rates and recalibrated by the nine-season fit. The weeks
after keep the team model's. The prices are usually out two or three days before a round; a
plan made earlier says it used the model's goals. `--no-odds` turns it off.

### Personas: the managers who are good every year

`fpl study persona` studies the managers who finish high every season rather than this one:
every crawled manager with four or more of the last six seasons inside the top 50,000 (403
managers, 302 with decisions read), chosen on past seasons alone so this season's results cannot
pick them. Named managers can be followed whatever their rank (`--add <entry>`). The first is
Harry Daniels (entry 3054): 15,460 points over 2020/21–2025/26, the most of the 33,258 crawled
managers who played all six, with five top-10k finishes (3,819, 1,345, 510, 5,401, 6,470, then
26,743). This season he was 244,542th after GW14.

Only this season's decisions exist anywhere: FPL deletes picks and transfers when a season ends.
So the named managers' own are archived under `data/snapshots/personas/` (a few kilobytes, for a
weekly commit), and before each deadline their likely sale and buy is logged there and scored
once the deadline passes.

**The model backs their transfers but rarely names their player.** Net moves outside Wildcards
and Free Hits, GW2–14, with the model as it stood at each deadline:

| | Harry Daniels | Elite pool | Last season's top 10k |
|---|---|---|---|
| Moves | 12 | 3,151 | 9,366 |
| The model's 8-week gain is positive | 83% | 82% | 79% |
| The buy's percentile among affordable players, by the model | 98th | 96th | 96th |
| The same player the model would have bought | 17% | 19% | 19% |
| Actual gain over the model's pick for the same sale, 4 weeks | +1.6 | +0.2 | +0.6 |

On captaincy the pool agreed with the model in 72% of weeks, and its captains scored 7.26 a week
against the model's 7.10. Harry overruled it in five weeks of fourteen, mostly for Haaland, and
gained 12 points.

**Their choices are predictable, and they lean on next week.** Given the player sold, a
conditional logit picks the buy from about 215 affordable players. Fitted on the pool, scored on
gameweeks the fit did not see:

| Ranking the candidates by | Named first | In the top 5 |
|---|---|---|
| The model's eight-week projection | 31% | 74% |
| ... and its next-week projection | 42% | 81% |
| Ownership and this week's transfers alone | 41% | 84% |
| All eight inputs: the elite style | **55%** | **89%** |

Per standard deviation the style weights the model's next-week projection +2.65 and its
eight-week sum +0.30. Sales are harder: the style names the sold player first 40% of the time
from a 14-man squad (7% by chance), the model's projections alone 11%. What decides a sale is
mostly not in these inputs.

**One style, not personalities.** Fitted to each of 80 managers with eight or more buys and
shrunk toward the pool, personal models predicted their own held-out weeks worse than the pool's
at every strength of shrinkage (−0.21, −0.08, −0.02 nats a choice; better for 30–45% of them). A
mixture of two styles did no better than one on held-out weeks (+0.005, SE 0.008), and three did
worse. Through GW13 two styles had looked real (+0.022, SE 0.008); one more week of data removed
it, which is why the bar is held-out likelihood at two standard errors. Harry's tuned model named
his buy first in 7 of 12 held-out moves, the shared style in 8. A season of a manager's decisions
is too little to tell them from their peers.

**The lesson, tested: leaning on next week does not pay the planner.** `horizon_decay` weighs
each planned week at a fraction of the one before: points, hits and banked transfers alike.
Replayed over nine seasons on panel.5, against the default replayed with the same code:

| Each later week worth | Points a season | Against weighing all alike | Seasons up | Hits a season |
|---|---|---|---|---|
| 1.0, the default | 2,250 | | | 2.6 |
| 0.85 | 2,220 | −30 (SE 27) | 5 of 9 | 0.8 |
| 0.7 | 2,213 | −37 (SE 45) | 3 of 9 | 1.3 |

Not adopted: both lose, and the stronger lean loses more. The elite managers' lean on next week
probably rides on what they know at the deadline and the replay does not (who is fit, who will
start), so copying the lean without that knowledge only shortens the plan. The control matters:
the stored default trace (2,246) came from slightly earlier code, and differed by −34 to +90 a
season. Today's code replays to 2,250, deterministically (the first eight weeks of two seasons
were identical across runs on 2 and 9 workers).

### Four fixes found while planning GW16

**Injury flags were undone at clubs with several doubts.** The lineup step fills each club to
10.3 full appearances and three substitutes with a shared log-odds shift. A club with several
flagged players fell short once the news was applied, and the shift that refilled it lifted the
flagged players too. Before GW16, Calvert-Lewin, flagged 75%, came out 96% likely to feature,
his flagged Leeds team-mates Justin and Gudmundsson 95% and 94%, and Sunderland's Isidor and Rigg
100%. Players carrying news are now held where it left them while the club is filled around them,
and a final ceiling stops every later step from lifting anyone past FPL's percentage. All five
now sit at 75%, and their projections fell 0.4–0.9 points (Calvert-Lewin 3.78 to 3.06, Isidor
3.25 to 2.38). Historical panels carry no flags, so the replays are unchanged.

**A player bought twice was priced from his first purchase.** The API lists transfers newest
first, and reading them in that order let the oldest purchase win. They are now replayed oldest
first, so the latest purchase sets the selling price: a striker bought at 9.0m and again at 9.1m,
now 9.3m, sells for 9.2m, not 9.1m.

**Transfers carried out of the season's last gameweek were priced like any other.**
`milp.solve(final_gameweek=...)` gives the balance after the last gameweek no value, and the
advisor and the replay both pass it. Six of nine replayed seasons went into their final week
holding five and used one or two of them. Replayed with the fix, they use all five, for +1.5
points a season (SE 6.5, the eight seasons that compare directly): a defect fixed, not a gain.

**Weeks with two or three moves are now offered.** The planner builds its options under its
3-point price on each banked transfer, which almost never spends two in a week. Replayed, it sat
at the five-transfer cap in 75% of weeks and made two or more moves in 9%. The elite pool (274
managers with four or more top-50k finishes in six seasons) went into GW16 holding 2.5 on
average, 5% of them at the cap, and made two or more moves in about 30% of GW11–15's weeks. The
best two- and three-move weeks the free transfers cover are now added to the options, and the
ranking judges them with the rest. Before GW16 the three-move week led on rivals beaten, points
and robustness, while the planner's own price still chose one move, and the report says which is
which. Since 19 December the planner prices each further banked transfer at 0.75 of the one
before and charges itself eight points for a hit (above), so it makes two or more moves by
itself in about three weeks of ten and rarely pays for one.

### A learned policy, tested and not adopted

`fpl rl` tests whether a policy learned from the nine seasons makes two of the planner's
decisions better than its fixed constants do: how many transfers to make (rolling, or taking
hits) and when to play each chip. At each deadline the learner picks one of 14 actions:
- 0 to 3 transfers, with or without a Bench Boost or a Triple Captain;
- a Wildcard;
- a Free Hit.

The existing code picks the players.

- **Training** runs in a fast copy of the paper manager, about a second a season. The planner's
  solver takes nine seconds a gameweek. The copy:
  - makes greedy swaps from `swap_gains`;
  - uses a one-week solve for a Wildcard or Free Hit;
  - scores with the game's rules.
- **The learner** is fitted Q-iteration with gradient-boosted trees. It is trained on 1,260
  seasons, then one more round on its own play. The 1,260 seasons were played by:
  - randomised versions of the planner's thresholds;
  - a policy cloned from 3,000 top managers' 2026-27 decisions;
  - random play.
- **The test** plays each season with a learner that never saw it. The solver is held to the
  learner's transfer count and chip each week, scored by `execute_gameweek`, and paired against
  the planner season by season.

| panel.5, carried out by the solver | Points a season | vs the planner | Seasons up |
|---|---|---|---|
| Planner | 2,275 | | |
| The planner's thresholds as rules | 2,207 | −68 (SE 26) | 2 of 9 |
| Learned, rewarded with projected points | 2,163 | −112 (SE 38) | 1 of 9 |

It loses, by more than the noise floor.
- **Learning from the points actually scored failed even in the fast copy.** It came in 16 a
  season below the rules there, because 60–100 points of luck in a season swamp these decisions.
- **The learner rewarded with projected points beat the rules in the fast copy but lost when
  the solver carried out its choices.** It was 22 a season ahead of the rules in the fast copy
  (SE 28) and 44 behind them on the solver. The fast copy's greedy swaps rank decisions
  differently from the solver.
- **What it learned is the wrong shape:**
  - it plays the Triple Captain in GW1 every season;
  - it makes a transfer nearly every week;
  - it plays most of its second-half chips by GW24, where the planner keeps them for the run-in
    (GW33–38).

  The second half alone costs it 39 projected points.
- **The rules lose through hits:** 20 a season, against the planner's 3.

The planner's decisions stay as they are. The top managers' choices are no better a guide: a
classifier fitted to them predicts their GW10 action 46% of the time, against 49% for always
guessing their most common one.

## Known limitations

Stated because they affect how much to trust an answer, not buried:

- **Bonus is the weakest component until roughly GW5.** FPL reworked the BPS weights for 2026/27
  and did not publish them; the model fits them from observed matches, starting from a 2025-26 prior.
- **The price fields are new and undocumented.** `price_change_percent`, `price_change_projections`
  and friends are calibrated from logged snapshots, with the classical net-transfer model as the
  fallback until enough moves are observed.
- **Rivals' upcoming squads are unknowable.** Picks are public only after a deadline, so mini-league
  analysis uses each rival's last completed gameweek plus a template-drift assumption.
- **A backtest cannot validate bonus or prices for 2026/27**, because the rules changed. It
  validates the engine — fixtures, minutes, goals, assists, clean sheets.
- **Starting defenders run about 0.2 points a week high**: the minutes model is over-confident
  about likely-starting defenders alone (57.5% play an hour against a predicted 64% in the middle
  band), and the team model predicts clean sheets about 6% too often.
- **A player back from one missed match is projected at the historical rate** for regular starters
  who miss one: 45% to play an hour next time, 59% five matches on. History records no injury
  flags, so a 75% knock, which probably returns faster than that average, cannot be told apart
  from a player who was dropped.
- **FPL's flag is the only news the model reads.** A manager saying a flagged player has trained
  all week does not move it, so news like that has to be planned around by hand. The same goes
  for a player back from a long absence: the minutes model reads recent appearances, so a fit
  João Pedro, back after eight missed matches, projected 0.7 points a week until he plays.
- **Replayed season totals carry about ±40 points of path noise.** A one-transfer difference early
  in a season sends the plan down a different path. Compare planners over all nine seasons, paired,
  never on one.
- **Doubles and blanks do not exist yet.** All 38 gameweeks currently have ten fixtures; chip values
  will shift materially as postponements land, and the roadmap recomputes on every run.

## Layout

```
src/fplass/
  api.py            FPL public API client (cached, retrying)
  scoring.py        the points function — the foundation everything rests on
  ingest/           eleven seasons into DuckDB, plus the leakage-proof as_of view
  features/         team strength, minutes, per-90 rates, BPS, the order-flow layer
  sim/              Monte Carlo engine
  optimise/         transfer MILP, chip roadmap, mini-league objective, ranked alternatives
  options/          what flexibility is worth: revisions, transfer/bank/bench values, chip timing, news risk
  backtest/         the projection panel, the paper manager, live calibration
  study/            the top managers' crawl, cohorts, missed transfers, the cohort signal
  rl/               the learned transfer-count and chip policy (tested, not adopted)
  prices/           snapshots, calibration, buy-now-or-wait
  report/           the HTML dashboard published as an Artifact
  advise.py         the pipeline behind `fpl plan`
```
