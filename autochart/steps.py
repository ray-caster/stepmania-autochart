from fractions import Fraction

import numpy as np

from .profiles import MAX_REPEAT_RATE, PROFILES
from .smfile import Note

LEFT, DOWN, UP, RIGHT = range(4)
PANELS = ((LEFT, DOWN, UP), (RIGHT, DOWN, UP))
JUMPS = ((LEFT, RIGHT), (LEFT, UP), (LEFT, DOWN), (DOWN, RIGHT), (UP, RIGHT), (DOWN, UP))
JUMP_WEIGHTS = np.array([0.55, 0.1, 0.1, 0.1, 0.1, 0.05])


def _jumps(beats: np.ndarray, strength: np.ndarray, difficulty: str) -> set[int]:
    gaps = np.diff(beats)
    space = (np.r_[np.inf, gaps] >= 0.5) & (np.r_[gaps, np.inf] >= 0.5)
    subdivision = 0.5 if difficulty in ("Hard", "Challenge") else 1.0
    eligible = np.flatnonzero(space & np.isclose(beats % subdivision, 0))
    count = round(PROFILES[difficulty].jump_rate * len(beats))
    return set(eligible[np.argsort(-strength[eligible])[:count]])


def _holds(
    beats: np.ndarray, sustain: np.ndarray, difficulty: str, jumps: set[int], end_beat: float
) -> dict[int, float]:
    room = np.diff(beats, append=end_beat)
    minimum = 2.0 if difficulty in ("Beginner", "Easy") else 1.5
    eligible = [index for index in np.flatnonzero(room >= minimum) if index not in jumps]
    count = round(PROFILES[difficulty].hold_rate * len(beats))
    best = sorted(eligible, key=lambda index: -sustain[index])[:count]
    return {index: min(4.0, np.floor((room[index] - 0.5) * 2) / 2) for index in best}


def _row(beat: float, panels: tuple[int, ...], symbol: str = "1") -> Note:
    row = ["0"] * 4
    for panel in panels:
        row[panel] = symbol
    return Note(Fraction(round(beat * 48), 48), "".join(row))


def select(
    beats: np.ndarray,
    strength: np.ndarray,
    sustain: np.ndarray,
    difficulty: str,
    seed: int,
    end_beat: float,
) -> list[Note]:
    if not len(beats):
        return []
    jumps = _jumps(beats, strength, difficulty)
    holds = _holds(beats, sustain, difficulty, jumps, end_beat)
    rng = np.random.default_rng(seed)
    repeat_budget = int(MAX_REPEAT_RATE * (len(beats) - len(jumps) - 1))
    positions = [LEFT, RIGHT]
    foot = int(rng.integers(2))
    previous = None
    notes = []
    for index, beat in enumerate(beats):
        if index in jumps:
            pair = JUMPS[rng.choice(len(JUMPS), p=JUMP_WEIGHTS)]
            notes.append(_row(beat, pair))
            positions = list(pair)
            foot = int(rng.integers(2))
            previous = None
            continue

        gap = beat - beats[index - 1] if index else np.inf
        if gap >= 1 and rng.random() < 0.15:
            foot = 1 - foot
        repeat = (
            previous is not None
            and gap >= 0.5
            and rng.random() < PROFILES[difficulty].jack_rate
            and previous in PANELS[1 - foot]
            and previous != positions[foot]
            and repeat_budget > 0
        )
        if repeat:
            repeat_budget -= 1
            panel = previous
            foot = 1 - foot
        else:
            options = [
                panel
                for panel in PANELS[foot]
                if panel != positions[1 - foot] and panel != previous
            ]
            weights = np.array([1.0 if panel in (LEFT, RIGHT) else 0.8 for panel in options])
            panel = options[rng.choice(len(options), p=weights / weights.sum())]

        if index in holds:
            notes.append(_row(beat, (panel,), "2"))
            notes.append(_row(beat + holds[index], (panel,), "3"))
        else:
            notes.append(_row(beat, (panel,)))
        positions[foot] = previous = panel
        foot = 1 - foot
    return notes
