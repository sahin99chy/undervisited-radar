#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one simulated Roblox snapshot (JSON with snapshot_date and games;
each game has id, name, creator, visits, favorites, avg_session_min,
days_since_release and 14 daily visit counts) from /input/<id>.in and
writes a ranked list of at most 10 eligible game ids (visits < 25,000)
to /output/<id>.out.

Method: a logistic forecaster fitted on the kit's 12 practice snapshots
(71 breakouts; leave-one-snapshot-out total 8.35/12, 11/12 passing at the
0.4 bar). Each eligible game gets a breakout probability from 15
features: sustained recent level (median of the last 2 non-zero days, so
a one-day spike does not count and the level tracks the game's current
pace instead of a stale 5-day average), a shrunken log-linear growth
slope (shrunk by nz/(nz+12), so a 2-day trend is mostly noise and a
14-day trend is real), favorites share,
session length, age, gap to 100k visits, history length, spike and
consistency measures, plus day-one / day-two launch flags (a 1-day-old
game with 700+ first-day visits broke out about a third of the time in
practice). Picks are the games with p > 0.22, best first, at most 10.
When the whole platform drifts down (established games' second-half
visits below their first half, and total drift under 0.075) the week is
a no-breakout week and the program outputs an empty list, which scores
1 there while any pick scores 0.

Stdlib only, deterministic (fixed weights, no randomness, ties broken
by game id), no network. Runs in well under 2s per snapshot.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 practice snapshots. W are the weights,
# B the bias, MU/SD the standardisation constants, in feature order.
W = [
    0.530982, 1.20102, 0.377814, 0.2538, -0.132921,
    0.424977, -0.476341, 0.21894, 0.252174, -1.215861,
    0.203253, -0.275556, -0.055354, 0.164248, -0.182821,
]
B = -5.115477
MU = [
    4.84657, 0.006426, 0.052467, 13.89871, 3.572775,
    8.059432, 3.226597, 2.46681, 0.27937, 1.123329,
    0.142685, 0.84086, 0.112493, 0.022366, 0.033978,
]
SD = [
    1.581241, 0.035845, 0.029847, 7.748136, 1.581743,
    1.316321, 1.650591, 0.510765, 0.815766, 0.640807,
    0.178759, 0.263845, 0.740532, 0.147869, 0.181174,
]

PICK_THRESHOLD = 0.22
MAX_PICKS = 10
GATE_DRIFT_TOTAL = 0.075
ELIGIBLE_VISITS = 25000


def _median(values):
    """Upper median of a non-empty list of numbers."""
    ordered = sorted(values)
    return float(ordered[len(ordered) // 2])


def _robust_slope(daily):
    """Log-linear slope of daily visits over the non-zero days.

    Fits log(v + 5) against day index, then refits once after dropping
    points more than 0.9 log-units off the line (one bad day should not
    set the trend).
    """
    pts = [(i, math.log(v + 5.0)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 2:
        return 0.0

    def _fit(points):
        n = len(points)
        sx = sum(p[0] for p in points)
        sy = sum(p[1] for p in points)
        sxx = sum(p[0] ** 2 for p in points)
        sxy = sum(p[0] * p[1] for p in points)
        den = n * sxx - sx * sx
        slope = (n * sxy - sx * sy) / den if den else 0.0
        intercept = (sy - slope * sx) / n
        return slope, intercept

    slope, intercept = _fit(pts)
    kept = [p for p in pts if abs(p[1] - (intercept + slope * p[0])) < 0.9]
    if 3 <= len(kept) < len(pts):
        slope, _ = _fit(kept)
    return slope


def game_features(g):
    """15 features for one game record, in the order W/MU/SD expect."""
    d = g["daily_visits"]
    nz = [v for v in d if v > 0]
    nzn = len(nz)

    recent = [v for v in d[-2:] if v > 0]
    level = _median(recent) if recent else 0.0

    slope = _robust_slope(d)
    # Shrink the slope toward 0 when there is little history.
    slope_s = slope * nzn / (nzn + 12.0)
    slope_s = min(max(slope_s, -0.05), 0.30)

    visits = g["visits"]
    favr = g["favorites"] / max(1, visits)
    gap = (100000 - visits) / 30.0

    first_week = [v for v in d[:7] if v > 0]
    if first_week:
        growth = math.log(level + 1) - math.log(_median(first_week) + 1)
    else:
        growth = 0.0

    med_all = _median(nz) if nz else 0.0
    spike = max(d) / max(1.0, med_all)
    lastshare = d[-1] / max(1, sum(d))
    cons = sum(1 for v in d[-7:] if v >= 0.5 * max(level, 1)) / 7.0

    mid = [v for v in d[7:11] if v > 0]
    if mid:
        accel = math.log(level + 1) - math.log(_median(mid) + 1)
    else:
        accel = 0.0

    return [
        math.log(level + 1),
        slope_s,
        favr,
        float(g["avg_session_min"]),
        math.log(g["days_since_release"]),
        math.log(visits),
        math.log(gap / max(level, 1)),
        math.log(nzn + 1),
        growth,
        math.log(spike + 1),
        lastshare,
        cons,
        accel,
        1.0 if nzn == 1 else 0.0,
        1.0 if nzn == 2 else 0.0,
    ]


def breakout_prob(g):
    z = B
    for wi, fi, mi, si in zip(W, game_features(g), MU, SD):
        z += wi * (fi - mi) / si
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank(snapshot):
    games = snapshot["games"]
    n_days = len(games[0]["daily_visits"]) if games else 14
    half = n_days // 2
    total = [0] * n_days
    est = [0] * n_days
    for g in games:
        for j, v in enumerate(g["daily_visits"]):
            total[j] += v
            if g["visits"] >= ELIGIBLE_VISITS:
                est[j] += v
    first_t = sum(total[:half]) or 1
    first_e = sum(est[:half]) or 1
    drift_total = (sum(total[half:]) - sum(total[:half])) / first_t
    drift_est = (sum(est[half:]) - sum(est[:half])) / first_e
    # No-breakout week: platform drifting down and established games
    # shrinking. Any pick scores 0 there; an empty list scores 1.
    if drift_est < 0 and drift_total < GATE_DRIFT_TOTAL:
        return []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_VISITS:
            continue
        p = breakout_prob(g)
        if p > PICK_THRESHOLD:
            scored.append((-p, g["id"]))
    scored.sort()
    return [gid for _, gid in scored[:MAX_PICKS]]


def find_input():
    if len(sys.argv) > 1:
        return sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not ins:
        raise SystemExit("no .in file under " + in_dir)
    name = ins[0]
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    stem = name[:-3] if name.endswith(".in") else name
    return os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out")


def main():
    in_path, out_path = find_input()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    if out_path is None:
        sys.stdout.write(json.dumps({"ranked": picks}) + "\n")
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
