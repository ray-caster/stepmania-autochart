from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

from .profiles import MAX_REPEAT_RATE, PROFILES
from .smfile import Chart, Note
from .steps import LEFT, RIGHT

FREE = -1
type Stance = tuple[int, int, int]


def _placements(stance: Stance, taps: tuple[int, ...], held: set[int], fast: bool):
    left, right, last = stance
    if len(taps) + len(held) > 2 or any(panel in held for panel in taps):
        yield stance, 1
        return
    if len(taps) == 2:
        for new_left, new_right in (taps, taps[::-1]):
            backwards = (new_left, new_right) == (RIGHT, LEFT)
            yield (new_left, new_right, FREE), int(backwards)
        return
    panel = taps[0]
    for foot in (0, 1):
        positions = [left, right]
        if positions[foot] in held:
            continue
        double_step = fast and foot == last and positions[foot] != panel
        if positions[1 - foot] == panel:
            positions[1 - foot] = FREE
        positions[foot] = panel
        backwards = positions == [RIGHT, LEFT]
        yield (positions[0], positions[1], foot), int(backwards or double_step)


def parity_violations(notes: list[Note]) -> int:
    costs: dict[Stance, int] = {(LEFT, RIGHT, FREE): 0}
    held: set[int] = set()
    previous = None
    for note in notes:
        held.difference_update(panel for panel, symbol in enumerate(note.row) if symbol == "3")
        taps = note.presses
        if not taps:
            continue
        fast = previous is not None and note.beat - previous <= 0.5
        next_costs: dict[Stance, int] = {}
        for stance, cost in costs.items():
            for target, penalty in _placements(stance, taps, held, fast):
                total = cost + penalty
                if target not in next_costs or total < next_costs[target]:
                    next_costs[target] = total
        costs = next_costs
        held.update(panel for panel in taps if note.row[panel] in "24")
        previous = note.beat
    return min(costs.values())


@dataclass(frozen=True)
class Check:
    steps: int
    nps: float
    violations: int
    repeat_rate: float
    warnings: tuple[str, ...]


def check(chart: Chart, beat_to_time: Callable[[float], float]) -> Check:
    taps = [note for note in chart.notes if note.presses]
    span = 0.0
    if taps:
        span = beat_to_time(float(taps[-1].beat)) - beat_to_time(float(taps[0].beat))
    nps = len(taps) / max(span, 1.0)
    presses = [note.presses for note in taps]
    singles = sum(len(row) == 1 for row in presses)
    repeats = sum(len(first) == 1 and first == second for first, second in pairwise(presses))
    repeat_rate = repeats / max(singles - 1, 1)
    violations = parity_violations(chart.notes)
    low, high = PROFILES[chart.diff].nps_band
    warnings = []
    if len(taps) < 10:
        warnings.append("too few steps to assess density")
    elif not low <= nps <= high:
        warnings.append(f"density outside {low}–{high} steps/s")
    if violations:
        warnings.append(f"{violations} footwork violations")
    if repeat_rate > MAX_REPEAT_RATE:
        warnings.append(f"{repeat_rate:.0%} repeated arrows")
    return Check(len(taps), nps, violations, repeat_rate, tuple(warnings))
