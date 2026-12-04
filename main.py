#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot of Roblox game records and writes a ranked shortlist
of game ids (at most 10) most likely to pass 100,000 total visits within the
30 days after the snapshot. Only games under 25,000 total visits are eligible.

How it runs
------------
The grader mounts one case at /input/<id>.in and expects the answer at
/output/<id>.out. This program also accepts --input/--output paths, or reads
stdin and writes stdout when no input file is present, so it can be checked
locally without the sandbox layout.

How it scores
-------------
Each game gets a breakout probability from a small logistic model over
features of its 14-day visit history:

* level: the fitted daily-visit level at the snapshot, from a robust
  log-linear fit that trims one-day spikes (a spike day is clipped against
  the median of its neighbours first, so a single viral day cannot fake a
  high level, while a genuine launch step survives because its neighbours
  are high too);
* slope: the fitted daily growth rate over the game's active days only
  (days since its first non-zero day), so a new launch is not credited
  with growth for the days before it existed;
* launch shape: median level over active days, and a young-launch term,
  because a game a few days old at a high daily level still has its
  ramp ahead of it, while the same level flat for two weeks does not;
* staying power: favorites/visits share and average session length, the
  two noisy signals of whether growth lasts;
* spike penalty: the largest single day over the fitted level;
* consistency: how many of the last 7 days beat the previous week's
  median, and a 30-day projection of total visits under the fitted
  growth (12 days of growth, then flat).

The week itself is classified from the platform: the median log-slope of
established games (>= 25,000 visits) and the platform's last-3-days over
first-3-days visit ratio. In a week where the whole platform drifts down
hard, nothing breaks out, so the answer is the empty list (any pick in
such a week scores 0). Otherwise the expected number of breakouts is
estimated from the platform ratio and caps the list length: a short list
in a quiet week (a long list dilutes the few true breakouts), up to 10
in a viral week.

The model weights below were fitted on the 12 public practice snapshots
(about 2,300 eligible games, 68 breakouts) with plain gradient descent;
they are constants in this file, so the program is fully offline and
deterministic: the same input always produces the same bytes.
"""

import json
import math
import os
import statistics
import sys

MAX_VISITS = 25000
BREAKOUT_VISITS = 100000
MAX_PICKS = 10
THRESHOLD = 0.2

# Logistic model fitted on the 12 public practice snapshots.
_FEATURES = [
    "log_level", "log_actmed", "slope", "slope_act", "young_level",
    "level_slope", "fav", "sess", "log_age", "spike", "r7",
    "level_need", "consist", "grow_days", "log_proj", "proj_ratio",
]
_WEIGHTS = [
    0.479081, 0.451577, -0.173508, 0.657685, -0.267937, 0.260943,
    0.363346, 0.283054, -0.128637, -0.460475, 0.007317, -0.164102,
    -0.077221, 0.504181, 0.388636, 0.122019,
]
_BIAS = -4.973257
_MEANS = [
    2.02588, 1.987413, 0.010675, 0.010093, 0.422299, 0.028408,
    0.052467, 0.395435, 3.572775, 2.601899, 3.339503, 0.12572,
    0.515392, 0.558495, 4.017264, 0.281923,
]
_SDS = [
    0.661602, 0.638019, 0.086615, 0.064039, 0.972084, 0.21561,
    0.029847, 0.215831, 1.581743, 3.49718, 6.025282, 1.545071,
    0.363127, 0.221152, 0.596707, 1.572719,
]


def _median(values):
    return statistics.median(values) if values else 0.0


def _winsorize(daily, mult=3.0, half=3):
    """Clip each day to ``mult`` times the median of the non-zero days in a
    centred window around it. A one-day spike is cut back to the level its
    neighbours support; a launch step is not, because its neighbours are
    high too; a day surrounded only by zeros is left alone."""
    n = len(daily)
    out = []
    for t, x in enumerate(daily):
        window = [v for v in daily[max(0, t - half):min(n, t + half + 1)] if v > 0]
        if not window:
            out.append(x)
            continue
        cap = mult * max(_median(window), 1)
        out.append(min(x, cap))
    return out


def _linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return slope, my - slope * mx


def _robust_logfit(xs, ys):
    """Log-linear fit that drops the worst outlier (up to 3 rounds) when it
    sits far off the line, so a fading spike cannot bend the trend."""
    keep = list(range(len(xs)))
    for _ in range(3):
        slope, inter = _linfit([xs[i] for i in keep], [ys[i] for i in keep])
        bad = sorted(
            ((abs(ys[i] - (inter + slope * xs[i])), i) for i in keep),
            reverse=True,
        )
        if bad and bad[0][0] > 0.6 and len(keep) > 5:
            keep.remove(bad[0][1])
        else:
            break
    return slope, inter


def _log_slope(daily):
    """Plain log-slope of a whole daily series (used for the platform)."""
    n = len(daily)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(max(x, 1)) for x in daily]
    slope, _ = _linfit(xs, ys)
    return slope


def game_features(game):
    """Feature dict for one game record, or None when the record is unusable."""
    try:
        gid = game["id"]
        visits = int(game["visits"])
        daily = [max(0, int(x)) for x in game["daily_visits"]]
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(gid, str) or not daily:
        return None
    n = len(daily)
    first = next((i for i, x in enumerate(daily) if x > 0), n)
    active = n - first
    wins = _winsorize(daily)

    xs = list(range(first, n))
    ys = [math.log(x + 1) for x in wins[first:]]
    if len(xs) >= 2:
        slope, inter = _robust_logfit(xs, ys)
    else:
        slope, inter = 0.0, math.log(wins[-1] + 1)
    slope = max(-0.2, min(0.35, slope))
    level = max(math.exp(inter + slope * (n - 1)) - 1, 0.0)

    active_days = daily[first:]
    act_med = _median(active_days)
    prev_med = _median(daily[:7])
    recent_med = _median(daily[-7:])
    need = max((BREAKOUT_VISITS - visits) / 30.0, 1.0)
    try:
        fav = float(game.get("favorites", 0)) / max(visits, 1)
    except (TypeError, ValueError):
        fav = 0.0
    fav = min(max(fav, 0.0), 1.0)
    try:
        sess = min(float(game.get("avg_session_min", 0) or 0), 35.0) / 35.0
    except (TypeError, ValueError):
        sess = 0.0
    try:
        age = max(int(game.get("days_since_release", 1) or 1), 1)
    except (TypeError, ValueError):
        age = 1

    # 30-day projection: fitted growth for 12 more days, then flat.
    growth = max(0.0, min(slope, 0.25))
    projected = float(visits)
    day_level = level
    for t in range(1, 31):
        if t <= 12:
            day_level = level * (1.0 + growth) ** t
        projected += day_level

    young = 1.0 if age <= 7 else 0.0
    log_level = math.log10(level + 1)
    return {
        "id": gid,
        "visits": visits,
        "log_level": log_level,
        "log_actmed": math.log10(act_med + 1),
        "slope": slope,
        "slope_act": slope * (active / 14.0),
        "young_level": log_level * young,
        "level_slope": log_level * slope,
        "fav": fav,
        "sess": sess,
        "log_age": math.log(age),
        "spike": min(max(daily) / max(level, 1.0), 20.0),
        "r7": min(recent_med / max(prev_med, 1), 20.0),
        "level_need": level / need,
        "consist": sum(1 for x in daily[-7:] if x > prev_med) / 7.0,
        "grow_days": (
            sum(1 for i in range(max(1, n - 6), n) if wins[i] >= wins[i - 1]) / 6.0
        ),
        "log_proj": math.log10(max(projected, 1)),
        "proj_ratio": projected / 100000.0,
    }


def breakout_probability(feat):
    z = _BIAS
    for w, name, mu, sd in zip(_WEIGHTS, _FEATURES, _MEANS, _SDS):
        z += w * (feat[name] - mu) / sd
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def week_stats(games):
    """Platform drift: median log-slope of established games and the ratio
    of the platform's last-3-days visits to its first-3-days visits."""
    established = [g for g in games if _safe_visits(g) >= MAX_VISITS]
    slopes = [_log_slope(_safe_daily(g)) for g in established if _safe_daily(g)]
    med_est = _median(slopes) if slopes else 0.0
    last3 = sum(sum(_safe_daily(g)[-3:]) for g in games)
    first3 = sum(sum(_safe_daily(g)[:3]) for g in games)
    ratio = last3 / max(first3, 1)
    return med_est, ratio


def _safe_visits(game):
    try:
        return int(game.get("visits", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _safe_daily(game):
    try:
        return [max(0, int(x)) for x in game.get("daily_visits", [])]
    except (TypeError, ValueError):
        return []


def rank_games(snapshot):
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    med_est, ratio = week_stats(games)

    # No-breakout week: the whole platform drifts down hard. Any pick
    # scores 0 there, so the only passing answer is the empty list.
    if med_est <= -0.018 and ratio < 1.08:
        return []

    # Expected breakout count from the platform ratio, capping the list:
    # a long list in a quiet week dilutes the few true breakouts.
    if ratio >= 1.45:
        max_picks = MAX_PICKS
    elif ratio >= 1.28:
        max_picks = 6
    else:
        max_picks = 3

    scored = []
    for game in games:
        if _safe_visits(game) >= MAX_VISITS:
            continue
        feat = game_features(game)
        if feat is None:
            continue
        p = breakout_probability(feat)
        if p >= THRESHOLD:
            scored.append((p, feat["id"]))
    # Highest probability first; id breaks ties so output bytes are stable.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:max_picks]]


def find_case_files(input_dir):
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        return []
    return [os.path.join(input_dir, name) for name in names if name.endswith(".in")]


def main(argv):
    args = list(argv[1:])
    input_path = None
    output_path = None
    i = 0
    while i < len(args):
        if args[i] == "--input" and i + 1 < len(args):
            input_path = args[i + 1]
            i += 2
        elif args[i] == "--output" and i + 1 < len(args):
            output_path = args[i + 1]
            i += 2
        else:
            i += 1

    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    case_id = None
    raw = None

    if input_path is not None:
        with open(input_path, "rb") as fh:
            raw = fh.read()
        case_id = os.path.splitext(os.path.basename(input_path))[0]
    else:
        files = find_case_files(input_dir)
        if files:
            with open(files[0], "rb") as fh:
                raw = fh.read()
            case_id = os.path.splitext(os.path.basename(files[0]))[0]
        elif not sys.stdin.isatty():
            raw = sys.stdin.buffer.read()

    try:
        snapshot = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        snapshot = {}
    ranked = rank_games(snapshot)
    text = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"

    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(text)
    elif case_id is not None:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
