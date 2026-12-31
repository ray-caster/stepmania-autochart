import hashlib
from pathlib import Path

import numpy as np

from .smfile import Chart, Song, parse_sm

PACKS = Path("data/packs")
SPLITS = ("train", "dev", "holdout")


def split_of(name: str) -> str:
    key = hashlib.sha1(name.lower().encode(), usedforsecurity=False).digest()
    bucket = int.from_bytes(key[:4], "big") % 100
    if bucket < 20:
        return "holdout"
    return "dev" if bucket < 35 else "train"


def songs(split: str, packs: Path = PACKS) -> list[Song]:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    selected, seen = [], set()
    for path in sorted(packs.rglob("*.sm")):
        name = path.parent.name.lower()
        if name in seen or split_of(name) != split:
            continue
        song = parse_sm(path)
        if song.music is None or not any(chart.stype == "dance-single" for chart in song.charts):
            continue
        seen.add(name)
        selected.append(song)
    if not selected:
        raise ValueError(
            f"No usable {split} charts in {packs}. Supply your own .sm packs with audio"
        )
    return selected


def chart_for(song: Song, difficulty: str) -> Chart | None:
    return next(
        (
            chart
            for chart in song.charts
            if chart.stype == "dance-single" and chart.diff == difficulty
        ),
        None,
    )


def reference_times(song: Song, chart: Chart) -> np.ndarray:
    return np.array([song.beat_to_time(float(beat)) for beat in chart.tap_beats])


def constant_tempo(song: Song) -> bool:
    return len(song.bpms) == 1 and not any(duration > 0 for _, duration in song.stops)
