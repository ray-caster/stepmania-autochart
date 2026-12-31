import math

import numpy as np

from .audio import FR, Features, at_times, centred_mean
from .model import PlacementModel
from .profiles import FIVE, PROFILES
from .smfile import Chart, Song

SUSTAIN_COLUMN = 12
END_MARGIN = 0.05


def grid_from_song(song: Song, duration: float) -> tuple[np.ndarray, np.ndarray]:
    if abs(song.offset) >= duration:
        raise ValueError("Reference offset magnitude must be shorter than the audio")
    times = []
    while (time := song.beat_to_time(len(times) / 4)) <= duration - END_MARGIN:
        times.append(time)
    return np.arange(len(times)) / 4, np.array(times)


def grid_from_tempo(bpm: float, beat_zero: float, duration: float) -> tuple[np.ndarray, np.ndarray]:
    seconds_per_beat = 60 / bpm
    first = max(0, math.ceil(-4 * beat_zero / seconds_per_beat))
    last = math.floor(4 * (duration - END_MARGIN - beat_zero) / seconds_per_beat)
    beats = np.arange(first, last + 1) / 4
    if len(beats) < 2:
        raise ValueError("Too few grid positions in the audio. Check the tempo and offset")
    return beats, beat_zero + beats * seconds_per_beat


def active_span(feat: Features) -> tuple[float, float]:
    volume = centred_mean(feat["rms"].astype(np.float64), int(FR))
    low, high = np.percentile(volume, (10, 90))
    active = np.flatnonzero(volume >= low + 0.3 * (high - low))
    if not len(active):
        return 0.0, float(feat["dur"])
    return float(active[0] / FR), float(active[-1] / FR)


def _normalise(values: np.ndarray) -> np.ndarray:
    return values / (np.percentile(values, 95) + 1e-6)


def _standardise(values: np.ndarray) -> np.ndarray:
    return (values - np.median(values)) / (values.std() + 1e-6)


def _shift(values: np.ndarray, shift: int) -> np.ndarray:
    result = np.roll(values, shift)
    if shift > 0:
        result[:shift] = 0
    elif shift < 0:
        result[shift:] = 0
    return result


def grid_features(feat: Features, beats: np.ndarray, times: np.ndarray) -> np.ndarray:
    if not len(times):
        raise ValueError("No step positions fall inside the audio")
    onsets = _normalise(at_times(feat["env"], times, 2))
    percussion = _normalise(at_times(feat["perc"], times, 2))
    bands = [_normalise(band) for band in at_times(feat["bands"], times, 2)]
    volume = _standardise(at_times(feat["rms"], times, 0))
    harmonic = _standardise(at_times(feat["harm"], times, 0))
    sustain = np.mean([_shift(harmonic, -k) for k in (1, 2, 3, 4)], axis=0) - harmonic
    context = [_shift(onsets, k) for k in (-4, -2, -1, 1, 2, 4)]
    local = centred_mean(onsets, 17)
    density = centred_mean(onsets, 65)
    position = np.round(beats * 4).astype(int) % 16
    beat_length = np.gradient(times) * 4 if len(times) > 1 else np.full(len(times), 0.5)
    start, end = active_span(feat)
    inactive = (times < start) | (times > end)
    progress = times / max(float(feat["dur"]), 1.0)
    columns = [
        onsets,
        percussion,
        *bands,
        volume,
        harmonic,
        sustain,
        *context,
        onsets / (local + 1e-6),
        local,
        density,
        position,
        position % 4,
        position // 4,
        beat_length,
        inactive,
        progress,
    ]
    return np.stack(columns, axis=1).astype(np.float32)


def with_diff(rows: np.ndarray, index: int) -> np.ndarray:
    return np.column_stack((rows, np.full(len(rows), index, np.float32)))


def labels(chart: Chart, beats: np.ndarray) -> np.ndarray:
    taps = {int(beat * 4) for beat in chart.tap_beats if (beat * 4).denominator == 1}
    return np.array([round(beat * 4) in taps for beat in beats], dtype=np.int8)


def pick(scores: np.ndarray, count: int, min_gap: int, allowed: np.ndarray) -> np.ndarray:
    blocked = ~allowed
    selected = []
    for index in np.argsort(-scores, kind="stable"):
        if len(selected) >= count:
            break
        if not blocked[index]:
            selected.append(index)
            blocked[max(0, index - min_gap + 1) : index + min_gap] = True
    return np.sort(np.array(selected, dtype=int))


def baseline(feat: Features, times: np.ndarray, difficulty: str) -> np.ndarray:
    profile = PROFILES[difficulty]
    start, end = active_span(feat)
    allowed = (times >= start) & (times <= end)
    strengths = at_times(feat["env"], times, 2)
    count = int(profile.median_nps * (end - start))
    return pick(strengths, count, profile.min_gap, allowed)


def place_steps(
    model: PlacementModel,
    rows: np.ndarray,
    times: np.ndarray,
    active: tuple[float, float],
    difficulty: str,
) -> np.ndarray:
    profile = PROFILES[difficulty]
    probabilities = model.probabilities(rows, FIVE.index(difficulty))
    start, end = active
    allowed = (times >= start - 1) & (times <= end + 1)
    low, high = profile.nps_band
    span = max(end - start, 1.0)
    target = round(probabilities[allowed].sum())
    count = int(np.clip(target, np.ceil(low * 1.08 * span), np.floor(high * 0.92 * span)))
    return pick(probabilities, max(1, count), profile.min_gap, allowed)
