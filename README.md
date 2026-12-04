# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sahin99chy/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sahin99chy/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [Undervisited Radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): an offline program that reads one snapshot of Roblox game records and ranks the under-25,000-visit titles most likely to pass 100,000 visits within 30 days.

## How it works

`main.py` (Python 3.13, stdlib only) scores every eligible game with a
logistic forecaster fitted on the kit's 12 practice snapshots, then outputs
the games with breakout probability above 0.22, best first, at most 10.

Features per game (15): sustained recent level (median of the last
non-zero days, so one-day spikes don't count), shrunken log-linear growth
slope (a 2-day trend is mostly noise, a 14-day trend is real), favorites
share and session length as staying-power signals, age, gap to 100k visits,
history length, spike and consistency measures, and day-one / day-two
launch flags (a 1-day-old game with 700+ first-day visits breaks out
about a third of the time in the practice set).

Week-kind handling: when the whole platform drifts down (established
games' second-half visits below their first half, total drift under
0.075) the week is a no-breakout week and the program outputs an empty
list, which scores 1 there while any pick scores 0.

## Practice results (kit checker, bar 0.4)

| case | kind | score | | case | kind | score |
| ---- | ---- | ----- |-| ---- | ---- | ----- |
| ex1 | example | 1.0000 pass | | p07 | viral | 0.5649 pass |
| p01 | quiet | 0.1312 fail | | p08 | viral | 0.9364 pass |
| p02 | quiet | 0.6131 pass | | p09 | viral | 0.8669 pass |
| p03 | quiet | 0.7654 pass | | p10 | no-breakout | 1.0000 pass |
| p04 | normal | 0.4852 pass | | p11 | no-breakout | 1.0000 pass |
| p05 | normal | 0.6399 pass | | p12 | no-breakout | 1.0000 pass |
| p06 | normal | 0.6284 pass | | | | |

12 of 13 dev examples pass at the 0.4 bar (in-sample total 8.63 of 12).
Leave-one-snapshot-out, the honest estimate for unseen weeks, is 11 of 12
practice snapshots passing at 0.4 with total score 8.35. Quiet weeks are
the hard ones: with only 2-3 breakouts among ~200 eligible games, the
second breakout is often a 3-day-old launch whose 3-day trend points
down. Deterministic (byte-identical repeat runs) and fast (~0.05s per
snapshot, cap 2s).

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

It reads the single `<id>.in` under the input dir and writes `<id>.out`
(`{"ranked": [...]}`) to the output dir.
