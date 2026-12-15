"""Convert timestamped beats to normalized linear motion."""

import itertools
import json
from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median
from typing import Literal

Mode = Literal["down", "up", "alternate"]
Action = tuple[float, float]


@dataclass(frozen=True)
class MotionSettings:
    mode: Mode = "down"
    fast_bpm: float = 0
    max_speed: float = 0  # Percentage points of travel per second.
    fast_policy: str = "alternate"


@dataclass(frozen=True)
class ScriptSettings:
    fill_gaps: bool = False


def _ordered_beats(beats_s: list[float]) -> list[float]:
    return sorted({beat for beat in beats_s if isfinite(beat) and beat >= 0})


class MotionPlanner:
    """Extend the same causal plan for a file or a live stream."""

    def __init__(self, settings):
        self.settings = settings
        self.actions = []
        self.intervals = []
        self.mode = settings.mode
        self.bpm = 0.0
        self.fast_count = self.slow_count = 0
        self.prior_beat = None
        self.motion_beat = None
        self.skip_next = False
        self.prior_high = False
        self.recovery = 0.25

    def copy(self):
        from copy import copy

        other = copy(self)
        other.actions = self.actions.copy()
        other.intervals = self.intervals.copy()
        return other

    def _append(self, at, target):
        if self.actions:
            then, pos = self.actions[-1]
            if at <= then:
                return
            if self.settings.max_speed > 0:
                travel = self.settings.max_speed * (at - then)
                target = max(pos - travel, min(target, pos + travel))
        self.actions.append((at, target))

    def _endpoint(self, high, span):
        speed = self.settings.max_speed
        travel = min(100, speed * span) if speed > 0 else 100
        return 50 + (travel if high else -travel) / 2

    def add(self, beat):
        if self.prior_beat is not None and beat <= self.prior_beat:
            return
        interval = 0 if self.prior_beat is None else beat - self.prior_beat
        typical = median(self.intervals) if self.intervals else 0.5
        new = self.prior_beat is None or interval > max(1.5, 3 * typical)
        if new:
            self.intervals.clear()
            self.mode = self.settings.mode
            self.fast_count = self.slow_count = 0
        else:
            self.intervals = (self.intervals + [interval])[-5:]
            if self.settings.fast_bpm and (
                self.settings.mode != "alternate" or self.settings.fast_policy == "half"
            ):
                if 60 / interval >= self.settings.fast_bpm:
                    self.fast_count += 1
                    self.slow_count = 0
                    if self.fast_count >= 3:
                        self.mode = self.settings.fast_policy
                else:
                    self.slow_count += 1
                    self.fast_count = 0
                    if self.slow_count >= 2:
                        self.mode = self.settings.mode
        self.bpm = 60 / median(self.intervals) if self.intervals else 0
        self.prior_beat = beat
        if self.mode == "half":
            self.skip_next = not self.skip_next
            if self.skip_next:
                return
        else:
            self.skip_next = False
        mode = self.settings.mode if self.mode == "half" else self.mode
        interval = 0 if self.motion_beat is None else beat - self.motion_beat
        high = mode == "up" or (mode == "alternate" and not new and not self.prior_high)
        if new:
            if self.motion_beat is not None:
                self.finish()
            self.recovery = 0.25
            lead = max(0, beat - self.recovery)
            if lead < beat:
                self._append(lead, 50)
            span = beat - lead
        else:
            self.recovery = min(0.5, 30 / self.bpm)
            span = interval
            if high == self.prior_high:
                span /= 2
                self._append(self.motion_beat + span, self._endpoint(not high, span))
        self._append(beat, self._endpoint(high, span))
        self.motion_beat, self.prior_high = beat, high

    def finish(self):
        if self.motion_beat is not None:
            self._append(self.motion_beat + self.recovery, 50)


def beat_modes(beats_s, settings):
    planner = MotionPlanner(settings)
    modes = []
    for beat in _ordered_beats(beats_s):
        planner.add(beat)
        modes.append((planner.mode, planner.bpm))
    return modes


def plan(beats_s: list[float], settings: MotionSettings) -> list[Action]:
    planner = MotionPlanner(settings)
    for beat in _ordered_beats(beats_s):
        planner.add(beat)
    planner.finish()
    return planner.actions


def _fill_single_missed_beats(
    beats: list[float], actions: list[Action], settings: MotionSettings
) -> list[Action]:
    """Bridge a two-beat interval only when cadence and outer endpoints agree."""
    intervals = [right - left for left, right in itertools.pairwise(beats)]
    candidates = []
    # Repeated subdivisions can look like isolated misses in shorter windows.
    evidence = 8
    for index in range(evidence, len(intervals) - evidence):
        gap = intervals[index]
        if gap > 1.5:
            continue
        neighbors = (
            intervals[index - evidence : index]
            + intervals[index + 1 : index + 1 + evidence]
        )
        cadence = median(neighbors)
        tolerance = cadence * 0.1
        if abs(gap / 2 - cadence) <= tolerance and all(
            abs(span - cadence) <= tolerance for span in neighbors
        ):
            candidates.append(index)

    # Three equally spaced omissions in an otherwise steady phrase form a
    # repeating rhythm. Preserve those rests even when each looks isolated.
    rests = set()
    for first, middle, last in zip(candidates, candidates[1:], candidates[2:]):
        if middle - first != last - middle:
            continue
        phrase = intervals[first : last + 1]
        cadence = median(phrase)
        omissions = (first, middle, last)
        if all(
            abs(span / (2 if i in omissions else 1) - cadence) <= 0.1 * cadence
            for i, span in enumerate(phrase, first)
        ):
            rests.update(omissions)
    gaps = [(beats[i], beats[i + 1]) for i in candidates if i not in rests]
    if not gaps:
        return actions

    trial = plan(beats + [(left + right) / 2 for left, right in gaps], settings)
    anchors = {at: index for index, (at, _) in enumerate(actions)}
    trial_anchors = {at: index for index, (at, _) in enumerate(trial)}
    filled = []
    start = 0
    for left, right in gaps:
        if not all(at in anchors and at in trial_anchors for at in (left, right)):
            continue
        a, b = anchors[left], anchors[right]
        c, d = trial_anchors[left], trial_anchors[right]
        if actions[a] != trial[c] or actions[b] != trial[d] or d - c <= b - a:
            continue
        if settings.max_speed > 0 and not _rounded_leg_within_limit(
            trial[c], trial[c + 1 : d], trial[d], settings.max_speed
        ):
            continue
        filled.extend(actions[start:a])
        filled.extend(trial[c:d])
        start = b
    filled.extend(actions[start:])
    return filled


def plan_script(
    beats_s: list[float], settings: MotionSettings, script: ScriptSettings
) -> list[Action]:
    """Plan a file preview and export using straight legs."""
    actions = plan(beats_s, settings)
    if script.fill_gaps:
        actions = _fill_single_missed_beats(_ordered_beats(beats_s), actions, settings)
    return actions


def _rounded_leg_within_limit(left, interior, right, limit):
    """Allow the original endpoints' rounding error, with no increase from shaping."""
    points = [(round(at * 1000), round(pos)) for at, pos in (left, *interior, right)]
    span_ms = points[-1][0] - points[0][0]
    if span_ms <= 0:
        return False
    anchor_speed = 1000 * abs(points[-1][1] - points[0][1]) / span_ms
    limit = max(limit, anchor_speed)
    return all(
        end > start and 1000 * abs(b - a) <= limit * (end - start) + 1e-9
        for (start, a), (end, b) in itertools.pairwise(points)
    )


def position_at(actions: list[Action], time_s: float) -> float:
    """Interpolate a planned position, holding the nearest endpoint outside it."""
    if not actions:
        return 50
    index = bisect_right(actions, time_s, key=lambda action: action[0])
    if index == 0:
        return actions[0][1]
    if index == len(actions):
        return actions[-1][1]
    left_at, left_pos = actions[index - 1]
    right_at, right_pos = actions[index]
    fraction = (time_s - left_at) / (right_at - left_at)
    return left_pos + fraction * (right_pos - left_pos)


def export_funscript(path: str | Path, actions: list[Action]) -> None:
    """Write timestamps in milliseconds and positions as integer percentages."""
    rounded = {round(at * 1000): round(pos) for at, pos in actions}
    payload = {
        "version": "1.0",
        "inverted": False,
        "range": 100,
        "actions": [{"at": at, "pos": rounded[at]} for at in sorted(rounded)],
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


"""File-only planning at integer milliseconds and integer funscript positions."""

from dataclasses import dataclass, replace
from itertools import pairwise
from math import cos, isfinite, pi
from statistics import median



# 800 mm/s over 125 mm. Budget in integer positions after time quantization.
MAX_PPS = 640


@dataclass(frozen=True)
class Generation:
    strategy: str = "Classic"
    low: int = 0
    high: int = 100
    placement: str = "Center"
    first: str = "Down"
    confirm: int = 3
    return_pct: int = 50
    pause_ms: int = 1500
    rest: int = 50
    lead_ms: int = 250
    recovery_ms: int = 250
    section_variation_pct: int = 0
    section_mode: str = "Pauses"
    cycle_hit: str = "Inherit"
    rapid_below_ms: int = 0
    rapid_run_ms: int = 0
    pattern_emphasis: bool = False
    candidate2_smoothing: bool = False
    slow_breaks: bool = False
    short_break_warmup: bool = False
    short_break_lead: bool = False
    simplify: bool = False

    def __post_init__(self):
        if type(self.simplify) is not bool or (self.simplify and self.strategy != "Adaptive"):
            raise ValueError("Simplification requires Adaptive and a boolean flag")
        if type(self.short_break_lead) is not bool or (self.short_break_lead and not self.short_break_warmup):
            raise ValueError("Full lead-in requires short break warm-up")
        if type(self.short_break_warmup) is not bool or (self.short_break_warmup and not self.slow_breaks):
            raise ValueError("Short break warm-up requires slow breaks")
        for flag in (self.candidate2_smoothing, self.slow_breaks):
            if type(flag) is not bool or (flag and self.strategy != "Adaptive"):
                raise ValueError("Candidate 2 smoothing and slow breaks require Adaptive booleans")
        if type(self.pattern_emphasis) is not bool or (
            self.pattern_emphasis and self.strategy != "Adaptive"
        ):
            raise ValueError("Pattern emphasis is a boolean option for Adaptive")
        for key, options in CHOICES.items():
            if getattr(self, key) not in options:
                raise ValueError(f"Invalid {key}")
        for key, (a, b) in LIMITS.items():
            n = getattr(self, key)
            if type(n) is not int or not a <= n <= b:
                raise ValueError(f"{key} must be an integer from {a} to {b}")
        if not 20 + self.section_variation_pct <= self.return_pct <= 80 - self.section_variation_pct:
            raise ValueError("Section timing splits must stay between 20 and 80 percent")
        if not self.low < self.rest < self.high:
            raise ValueError("Rest must be inside the export range")
        if self.lead_ms + self.recovery_ms > self.pause_ms:
            raise ValueError("Lead and recovery together exceed the minimum pause")
        if bool(self.rapid_below_ms) != bool(self.rapid_run_ms):
            raise ValueError("Set both rapid-run thresholds or leave both at zero")


CHOICES = {
    "cycle_hit": ("Inherit", "Bottom"),
    "section_mode": ("Pauses", "PausesAndRhythm"),
    "strategy": ("Classic", "Faithful", "Adaptive", "Alternate", "Cycle"),
    "placement": ("Center", "Bottom", "Top", "Sweep"),
    "first": ("Down", "Up"),
}
LIMITS = {
    "rapid_below_ms": (0, 1000),
    "rapid_run_ms": (0, 60000),
    "low": (0, 98),
    "high": (2, 100),
    "confirm": (1, 8),
    "return_pct": (20, 80),
    "section_variation_pct": (0, 30),
    "pause_ms": (300, 10000),
    "rest": (1, 99),
    "lead_ms": (1, 3000),
    "recovery_ms": (1, 3000),
}


def budget(ms):
    return ms * MAX_PPS // 1000


def faithful(beats, duration):
    raw = plan_script(beats, MotionSettings(mode="alternate"), ScriptSettings())
    knots = [(round(t * 1000), int(pos)) for t, pos in raw if t <= duration]
    amp = [abs(pos - 50) for _, pos in knots]
    for i, ((a, x), (b, y)) in enumerate(pairwise(knots)):
        span = budget(b - a)
        for j in (i, i + 1):
            cap = span if 50 in (x, y) else (span + int(knots[j][1] > 50)) // 2
            amp[j] = min(amp[j], cap)
    return [
        (t, 50 + (v if pos > 50 else -v))
        for (t, pos), v in zip(knots, amp, strict=True)
    ]


def phrases(times, g):
    start = 0
    for i, (a, b) in enumerate(pairwise(times)):
        typical = (
            median([y - x for x, y in pairwise(times[max(start, i - 5) : i + 1])])
            if i > start
            else 0
        )
        if b - a > max(g.pause_ms, 3 * typical):
            yield times[start : i + 1]
            start = i + 1
    if times:
        yield times[start:]


def rhythm_changes(group):
    """Compare spacing distributions on either side of each possible boundary."""
    spans = [b - a for a, b in pairwise(group)]
    window = 12
    scores = {}
    for i in range(window, len(spans) - window + 1):
        # Trim outliers, retaining changes from even to mixed spacing.
        left = sorted(spans[i - window:i])
        right = sorted(spans[i:i + window])
        distances = [abs(a - b) for a, b in zip(left, right)]
        score = sum(distances[2:-2]) / max(sum(left[2:-2]), sum(right[2:-2]))
        if score >= 0.20:
            # Resolve flat scores at a clean tempo step with the untrimmed data.
            scores[i] = score, sum(distances)
    blocked = set()
    selected = []
    for i in sorted(scores, key=scores.get, reverse=True):
        if i not in blocked:
            selected.append(i)
            blocked.update(range(i - window + 1, i + window))
    return sorted(selected)


def timed_sections(times, g):
    """Assign settings per interval without splitting motion at rhythm changes."""
    step = g.section_variation_pct
    if not step or not times or g.strategy not in ("Adaptive", "Cycle"):
        for group in phrases(times, g):
            yield group, [g] * (len(group) - 1)
        return
    rng = Random(times[0])
    bag = []
    previous = None
    for group in phrases(times, g):
        changes = rhythm_changes(group) if g.section_mode == "PausesAndRhythm" else []
        settings = []
        for start, stop in pairwise([0, *changes, len(group) - 1]):
            if not bag:
                bag = [g.return_pct - step, g.return_pct, g.return_pct + step]
                rng.shuffle(bag)
                if bag[-1] == previous:
                    bag[0], bag[-1] = bag[-1], bag[0]
            previous = bag.pop()
            section = replace(g, return_pct=previous, section_variation_pct=0)
            settings.extend([section] * (stop - start))
        yield group, settings


def return_time(a, b, high, g):
    # Fraction of a complete cycle spent traveling toward the high end.
    return a + round((b - a) * (100 - g.return_pct if high else g.return_pct) / 100)


def sustained_cycles(spans, g):
    """Keep returns except throughout a qualifying uninterrupted fast run."""
    cycles = [True] * len(spans)
    start = elapsed = 0
    for i, dt in enumerate([*spans, g.rapid_below_ms]):
        if dt < g.rapid_below_ms:
            elapsed += dt
            continue
        if elapsed >= g.rapid_run_ms:
            cycles[start:i] = [False] * (i - start)
        start, elapsed = i + 1, 0
    return cycles


def pattern_targets(group, g):
    """Map hits to (direction, position) for consecutive matching rapid bursts."""
    if not g.pattern_emphasis:
        return {}
    cutoff = g.rapid_below_ms or 180
    spans = [b - a for a, b in pairwise(group)]
    runs = []
    start = 0
    for i, gap in enumerate([*spans, cutoff]):
        if gap >= cutoff:
            runs.append(group[start:i+1])
            start = i + 1

    def matches(a, b):
        if len(a) < 5 or len(a) != len(b):
            return False
        da, db = a[-1] - a[0], b[-1] - b[0]
        gap = b[0] - a[-1]
        return (max(da, db) <= 1.15 * min(da, db)
                and 2 * max(da, db) <= gap * (len(a) - 1) <= 8 * min(da, db))

    targets = {}
    top = True
    for i, run in enumerate(runs):
        if not i or not matches(runs[i-1], run):
            top = True
            if i + 1 == len(runs) or not matches(run, runs[i+1]):
                continue
        width = min(max(1, round(0.6 * (g.high - g.low))),
                    min(budget(b - a) for a, b in pairwise(run)))
        low = g.high - width if top else g.low
        for j, t in enumerate(run):
            high = top if j % 2 == 0 else not top
            targets[t] = high, low + width if high else low
        top = not top
    return targets


def endpoints(group, g, settings=None, targets=None):
    if targets is None:
        targets = pattern_targets(group, g)
    high = g.first == "Up"
    if group[0] in targets:
        high = targets[group[0]][0]
    out = [(group[0], high)]
    modes = ["Start"]
    spans = [b - a for a, b in pairwise(group)]

    if settings is None:
        settings = [g] * len(spans)

    def fits(i):
        dt = spans[i]
        part = round(dt * settings[i].return_pct / 100)
        return budget(min(part, dt - part)) >= g.high - g.low

    if g.strategy == "Adaptive" and g.rapid_below_ms:
        cycles = sustained_cycles(spans, g)
    elif g.strategy == "Adaptive":
        run = 0
        cycles = [False] * len(spans)
        for i in reversed(range(len(spans))):
            run = run + 1 if fits(i) else 0
            cycles[i] = run >= g.confirm
        for i in range(1, len(spans)):
            cycles[i] = cycles[i] or (cycles[i - 1] and fits(i))
    else:
        cycles = [g.strategy == "Cycle"] * len(spans)
    for i, (a, b) in enumerate(pairwise(group)):
        cycling = cycles[i]
        # If alternation ended high, use one descent to enter bottom-led
        # cycles. Keep the confirmed run active for subsequent intervals.
        enter_bottom = cycling and high and g.cycle_hit == "Bottom"
        if b in targets:
            cycling = high == targets[b][0]
            enter_bottom = False
        if cycling and not enter_bottom:
            out.append((return_time(a, b, high, settings[i]), not high))
        else:
            high = not high
        modes.append("Cycle" if cycling and not enter_bottom else "Alternate")
        out.append((b, high))
    return out, modes


def sweep_weights(nodes, caps, width):
    """Fraction of spare range below the stroke, measured in elapsed time."""
    weights = [0.5] * len(nodes)
    fast = [
        i for i, cap in enumerate(caps)
        if cap < width and nodes[i][1] is not None and nodes[i + 1][1] is not None
    ]
    start = 0
    while start < len(fast):
        end = start
        while end + 1 < len(fast):
            i, j = fast[end], fast[end + 1]
            # Bridge one ordinary leg, but never a break or a cycle-sized gap.
            if j > i + 1 and (j != i + 2 or caps[i + 1] >= 2 * width):
                break
            end += 1
        first, last = fast[start], fast[end] + 1
        origin = nodes[first][0]
        duration = nodes[last][0] - origin
        if duration > 5000:
            for k in range(first, last + 1):
                phase = (nodes[k][0] - origin) / duration
                weights[k] = (1 + cos(2 * pi * phase)) / 2
        start = end + 1
    return weights


def positions(nodes, g, targets=None):
    # Each hit shares its two surrounding travel budgets. Keep neighboring
    # extrema distinct. Favor the requested side when travel must shrink.
    caps = [budget(b - a) for (a, _), (b, _) in pairwise(nodes)]
    if any(v < 1 for v in caps):
        raise ValueError("Interval too short for distinct reversals at the speed limit")
    weights = sweep_weights(nodes, caps, g.high - g.low) if g.placement == "Sweep" else None
    result = []
    for i, (_, high) in enumerate(nodes):
        if high is None:
            result.append(g.rest)
            continue
        span = min([g.high - g.low] + caps[max(i - 1, 0) : i + 1])
        if weights is not None:
            bottom = g.low + int((g.high - g.low - span) * weights[i] + 0.5)
        else:
            bottom = {
                "Bottom": g.low,
                "Top": g.high - span,
                "Center": (g.low + g.high - span + 1) // 2,
            }[g.placement]
        result.append(bottom + span if high else bottom)
    # Constrain both sides of rests before distributing remaining travel.
    for i, (_, high) in enumerate(nodes):
        if high is None:
            continue
        for j in (i - 1, i + 1):
            if 0 <= j < len(nodes) and nodes[j][1] is None:
                cap = caps[min(i, j)]
                result[i] = (
                    min(g.rest + cap, max(g.rest + 1, result[i]))
                    if high
                    else max(g.rest - cap, min(g.rest - 1, result[i]))
                )
    # Extending one reversal uses only slack left by both adjacent legs.
    # Keep the selected placement on short runs.
    for i in range(len(nodes)):
        high = nodes[i][1]
        if high is None:
            continue
        bounds = [
            (result[j], caps[min(i, j)]) for j in (i - 1, i + 1) if 0 <= j < len(nodes)
        ]
        if high:
            result[i] = min([g.high] + [x + c for x, c in bounds])
        else:
            result[i] = max([g.low] + [x - c for x, c in bounds])
    # Apply the pattern before the final speed and reversal constraints.
    if targets:
        for i, (at, _) in enumerate(nodes):
            if at in targets:
                result[i] = targets[at][1]
    # A short first or last leg may sit entirely on the wrong side of rest.
    # Propagate reachable intervals backward, then choose the nearest feasible
    # position going forward. Reserve one point for every reversal.
    limits = [
        (g.rest, g.rest) if high is None else (g.low, g.high) for _, high in nodes
    ]
    rises = [y if y is not None else not x for (_, x), (_, y) in pairwise(nodes)]
    for i in reversed(range(len(caps))):
        a, b = limits[i + 1]
        left, right = (a - caps[i], b - 1) if rises[i] else (a + 1, b + caps[i])
        limits[i] = max(left, limits[i][0]), min(right, limits[i][1])
    for i, (a, b) in enumerate(limits):
        if i:
            p = result[i - 1]
            cap = caps[i - 1]
            lo, hi = (p + 1, p + cap) if rises[i - 1] else (p - cap, p - 1)
            a, b = max(a, lo), min(b, hi)
        if a > b:
            raise ValueError("The selected range and pause cannot fit these reversals")
        result[i] = min(b, max(a, result[i]))
    return [(node[0], pos) for node, pos in zip(nodes, result, strict=True)]


def short_bridge(left, section, g, lead):
    """Join the slow traverse to either the original lead-in or a speed-matched drop."""
    a, x = left
    b, y = section[0]
    if not lead and len(section) < 2:
        return None
    direction = 1 if y < g.rest else -1
    edge = g.high if direction > 0 else g.low
    same_side = (x < g.rest) == (direction > 0)
    turn = edge if same_side else x
    if lead:
        at, warm = lead[0]
    else:
        c, z = section[1]
        size = min(max(1, round((g.high - g.low) / 5)), abs(turn - y) - 1)
        if size < 1 or z == y:
            return None
        warm = y + direction * size
        minimum = (1000 * size + MAX_PPS - 1) // MAX_PPS
        at = b - max(minimum, round(size * (c - b) / abs(z - y)))
    points = []
    if same_side:
        out, back = abs(turn - x), abs(turn - warm)
        points.append((a + round((at - a) * out / (out + back)), turn))
    points.extend(lead or [(at, warm)])
    if any(t >= u or abs(p - q) > budget(u - t)
           for (t, p), (u, q) in pairwise([left, *points, (b, y)])):
        return None
    return points


def slow_bridge(left, right, g):
    """Interior turns only. Reserve roughly seven seconds at each end."""
    a, x = left
    b, y = right
    first_high = x < g.rest
    last_high = y < g.rest
    legs = round((b - a - 14000) / 1000)
    if legs % 2 != int(first_high != last_high):
        legs += 1
    intro = (b - a - legs * 1000) // 2
    return [(a + intro + i * 1000, g.high if first_high ^ bool(i % 2) else g.low)
            for i in range(legs + 1)]


def candidate2_legs(knots, targets):
    """Original Candidate 2 quarter points, except on emphasis strokes."""
    result = knots[:1]
    for (a, x), (b, y) in pairwise(knots):
        distance = abs(y - x)
        if a not in targets and b not in targets and distance >= 4 and b - a >= 40:
            for j in (1, 2, 3):
                t = a + round((b - a) * j / 4)
                f = (t - a) / (b - a)
                eased = f * f * (3 - 2 * f)
                goal = round(distance * (f + (eased - f) * 100 / 100))
                prev, pos = result[-1]
                lower = max(abs(pos - x) + 1, distance - budget(b - t))
                upper = min(distance - 1, abs(pos - x) + budget(t - prev))
                if lower <= upper:
                    result.append((t, x + (1 if y > x else -1) * max(lower, min(upper, goal))))
        result.append((b, y))
    return result


def simplify_points(knots, times):
    """Keep beats, turns and holds. Bound error to half a point and 1 ms."""
    if len(knots) < 3:
        return knots
    hits = set(times)
    keep = [0]
    for i in range(1, len(knots) - 1):
        t, p = knots[i]
        if t in hits or (p - knots[i - 1][1]) * (knots[i + 1][1] - p) <= 0:
            keep.append(i)
    keep.append(len(knots) - 1)
    pending = list(pairwise(keep))
    while pending:
        left, right = pending.pop()
        if right == left + 1:
            continue
        a, x = knots[left]
        b, y = knots[right]
        # Compare every original vertex against the proposed straight segment.
        error, split = max(
            (abs((knots[i][1] - x) * (b - a) - (knots[i][0] - a) * (y - x)), i)
            for i in range(left + 1, right)
        )
        if 2 * error > b - a or error > abs(y - x):
            keep.append(split)
            pending.extend(((left, split), (split, right)))
    return [knots[i] for i in sorted(keep)]


def check(knots, times, g):
    indexed = {at: i for i, (at, _) in enumerate(knots)}
    if any(not g.low <= x <= g.high for _, x in knots):
        raise ValueError("Position outside range")
    for (a, x), (b, y) in pairwise(knots):
        if b <= a or abs(y - x) > budget(b - a):
            raise ValueError("Timing or speed violation")
    for t in times:
        i = indexed.get(t)
        if i is None or (
            0 < i < len(knots) - 1
            and (knots[i - 1][1] - knots[i][1]) * (knots[i + 1][1] - knots[i][1]) <= 0
        ):
            raise ValueError(f"Cannot preserve reversal at {t} ms with these settings")


def plan_file(beats, duration, g, motion=None, script=None):
    if g.strategy == "Classic":
        motion = motion or MotionSettings()
        script = script or ScriptSettings()
        return plan_script(beats, motion, script), beat_modes(beats, motion)
    beats = sorted(beats)
    if any(not isfinite(t) or not 0 <= t <= duration for t in beats):
        raise ValueError("Hit outside media")
    times = [round(t * 1000) for t in beats]
    if len(times) != len(set(times)):
        raise ValueError("Two hits occupy the same millisecond")
    if g.strategy == "Faithful":
        g = Generation(strategy="Faithful")
        knots = faithful(beats, duration)
        modes = beat_modes(beats, MotionSettings(mode="alternate"))
    else:
        knots = []
        modes = []
        previous = None
        for group, settings in timed_sections(times, g):
            targets = pattern_targets(group, g)
            nodes, labels = endpoints(group, g, settings, targets)
            if group[0] >= 2:
                nodes.insert(0, (max(0, group[0] - g.lead_ms), None))
            if group[-1] + g.recovery_ms <= round(duration * 1000):
                nodes.append((group[-1] + g.recovery_ms, None))
            section = positions(nodes, g, targets)
            if g.candidate2_smoothing:
                section = candidate2_legs(section, targets)
            if g.slow_breaks and previous is not None:
                gap = group[0] - previous
                if gap >= 30000 or g.short_break_warmup:
                    end = len(knots) - 1
                    while knots[end][0] > previous:
                        end -= 1
                    incoming = [p for p in section if p[0] >= group[0]]
                    if gap >= 30000:
                        bridge = slow_bridge(knots[end], incoming[0], g)
                    else:
                        lead = section[:len(section) - len(incoming)] if g.short_break_lead else []
                        bridge = short_bridge(knots[end], incoming, g, lead)
                    # Keep the ordinary rest if a speed-safe bridge cannot fit.
                    if bridge is not None:
                        knots[end + 1:] = bridge
                        section = incoming
            knots.extend(section)
            previous = group[-1]
            for i, label in enumerate(labels):
                modes.append((label, 60000 / (group[i] - group[i - 1]) if i else 0))
    check(knots, times, g)
    if g.simplify:
        knots = simplify_points(knots, times)
        check(knots, times, g)
    return [(t / 1000, p) for t, p in knots], modes
