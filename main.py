#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one simulated Roblox snapshot (JSON: snapshot_date + games, each with
id, name, creator, visits, favorites, avg_session_min, days_since_release
and 14 daily visit counts) from /input/<id>.in and writes a ranked list of
at most 10 eligible game ids (visits < 25,000) to /output/<id>.out.

Method: a logistic forecaster fitted on the kit's 12 practice snapshots
(71 breakouts, leave-one-snapshot-out total score 7.67/12, 9/12 passing at
the 0.4 bar). Each eligible game gets a breakout probability from 15
features: sustained recent level (median of the last 3 non-zero days),
shrunken log-linear growth slope, favorites share, session length, age,
gap to 100k visits, history length, spike and consistency measures, plus
day-one / day-two launch flags. Picks are the games with p > 0.22, best
first, at most 10. When the whole platform drifts down (established games'
second-week visits below their first week, and total drift under 0.075)
the week is a no-breakout week and the program outputs an empty list,
which scores 1 there while any pick scores 0.

Stdlib only, deterministic (fixed weights, no randomness, ties broken by
game id), no network. Runs in well under 2s per snapshot.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 practice snapshots (features below, in
# order). Standardisation constants (mu, sd) from the same fit.
W = [
    0.511103, 1.11858, 0.385932, 0.22879, -0.160573,
    0.415065, -0.449595, 0.187345, 0.311063, -1.068297,
    0.598728, 0.150535, 0.068732, 0.034755, -0.235788,
]
B = -5.109132
MU = [
    4.690267, 0.008396, 0.052467, 13.89871, 3.572775,
    8.059432, 3.386312, 2.46681, 0.131028, 1.123329,
    0.142685, 0.884363, -0.039723, 0.022366, 0.033978,
]
SD = [
    1.518534, 0.042114, 0.029847, 7.748136, 1.581743,
    1.316321, 1.59263, 0.510765, 0.615369, 0.640807,
    0.178759, 0.230228, 0.442938, 0.147869, 0.181174,
]

PICK_THRESHOLD = 0.22
MAX_PICKS = 10
GATE_DRIFT_TOTAL = 0.075


def _log_fit(d):
    """Robust log-linear slope of daily visits over the non-zero days."""
    pts = [(i, math.log(v + 5.0)) for i, v in enumerate(d) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] ** 2 for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    slope = (n * sxy - sx * sy) / den if den else 0.0
    a = (sy - slope * sx) / n
    keep = [p for p in pts if abs(p[1] - (a + slope * p[0])) < 0.9]
    if 3 <= len(keep) < len(pts):
        n = len(keep)
        sx = sum(p[0] for p in keep)
        sy = sum(p[1] for p in keep)
        sxx = sum(p[0] ** 2 for p in keep)
        sxy = sum(p[0] * p[1] for p in keep)
        den = n * sxx - sx * sx
        if den:
            slope = (n * sxy - sx * sy) / den
    return slope


def features(g):
    """15 features for one game record."""
    d = g["daily_visits"]
    nz = [v for v in d if v > 0]
    last_nz = [v for v in d[-5:] if v > 0]
    if last_nz:
        s = sorted(last_nz)
        level = float(s[len(s) // 2])
    else:
        level = 0.0
    slope = _log_fit(d)
    # Shrink the slope toward 0 when there is little history: a 2-day
    # trend is mostly noise, a 14-day trend is real.
    slope_s = slope * len(nz) / (len(nz) + 8.0)
    slope_s = min(max(slope_s, -0.05), 0.30)
    visits = g["visits"]
    favr = g["favorites"] / max(1, visits)
    gap = (100000 - visits) / 30.0
    first_nz = [v for v in d[:7] if v > 0]
    if first_nz:
        s = sorted(first_nz)
        med_first = s[len(s) // 2]
        growth = math.log(level + 1) - math.log(med_first + 1)
    else:
        growth = 0.0
    med_all = sorted(nz)[len(nz) // 2] if nz else 0
    spike = max(d) / max(1, med_all)
    lastshare = d[-1] / max(1, sum(d))
    cons = sum(1 for v in d[-7:] if v >= 0.5 * max(level, 1)) / 7.0
    mid_nz = [v for v in d[7:11] if v > 0]
    if mid_nz:
        s = sorted(mid_nz)
        mid = s[len(s) // 2]
        accel = math.log(level + 1) - math.log(mid + 1)
    else:
        accel = 0.0
    nzn = len(nz)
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
    f = features(g)
    z = B
    for wi, fi, mi, si in zip(W, f, MU, SD):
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
            if g["visits"] >= 25000:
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
        if g["visits"] >= 25000:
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
    ins = sorted(
        f for f in os.listdir(in_dir) if f.endswith(".in")
    )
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
