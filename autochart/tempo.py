import math

import numpy as np

from .audio import FR, Features, centred_mean

PHASE_BINS = 48
PREFERRED_RANGE = (95, 200)


def validate(bpm: float | None, offset: float | None) -> None:
    if bpm is not None and not 1 <= bpm <= 1000:
        raise ValueError("BPM must be between 1 and 1000")
    if offset is not None and not math.isfinite(offset):
        raise ValueError("Offset must be a finite number of seconds")


def _fold(onsets: np.ndarray, bpm: float) -> np.ndarray:
    period = FR * 60 / bpm
    phase = (np.arange(len(onsets)) % period) / period
    bins = (phase * PHASE_BINS).astype(int) % PHASE_BINS
    histogram = np.bincount(bins, weights=onsets, minlength=PHASE_BINS)
    return histogram + 0.5 * (np.roll(histogram, 1) + np.roll(histogram, -1))


def _score(onsets: np.ndarray, bpm: float) -> float:
    histogram = _fold(onsets, bpm)
    return float(histogram.max() / (histogram.mean() + 1e-9))


def _find_bpm(onsets: np.ndarray) -> float:
    grid = np.arange(60.0, 240.0, 0.1)
    scores = np.array([_score(onsets, bpm) for bpm in grid])
    candidates = []
    for centre in grid[np.argsort(-scores)[:8]]:
        fine = np.arange(centre - 0.15, centre + 0.15, 0.005)
        candidates.append(max((_score(onsets, bpm), bpm) for bpm in fine))
    _, bpm = max(candidates)
    low, high = PREFERRED_RANGE
    if not low <= bpm < high:
        relatives = [bpm * ratio for ratio in (0.5, 2.0, 2 / 3, 1.5)]
        choices = [tempo for tempo in relatives if low <= tempo < high]
        if choices:
            bpm = max(choices, key=lambda candidate: _score(onsets, candidate))
    rounded = round(bpm)
    if abs(rounded - bpm) < 0.05 and _score(onsets, rounded) >= 0.995 * _score(onsets, bpm):
        return float(rounded)
    return float(bpm)


def _beat_zero(onsets: np.ndarray, bpm: float) -> float:
    histogram = _fold(onsets, bpm)
    peak = int(histogram.argmax())
    before = histogram[peak - 1]
    centre = histogram[peak]
    after = histogram[(peak + 1) % PHASE_BINS]
    curvature = before - 2 * centre + after
    delta = 0.5 * (before - after) / curvature if curvature else 0.0
    period = 60 / bpm
    return float(((peak + 0.5 + delta) / PHASE_BINS * period) % period)


def estimate(
    feat: Features, bpm: float | None = None, offset: float | None = None
) -> tuple[float, float]:
    validate(bpm, offset)
    if offset is not None and abs(offset) >= float(feat["dur"]):
        raise ValueError("Offset magnitude must be shorter than the audio")
    if bpm is not None and offset is not None:
        return bpm, -offset
    envelope = feat["env"].astype(np.float64)
    onsets = np.maximum(envelope - centred_mean(envelope, int(FR * 0.4)), 0)
    if not onsets.any():
        raise ValueError("No rhythmic onsets detected. Supply both --bpm and --offset")
    if bpm is None:
        bpm = _find_bpm(onsets)
    return bpm, _beat_zero(onsets, bpm) if offset is None else -offset


def sync_error(
    bpm: float, beat_zero: float, ref_bpm: float, ref_offset: float
) -> tuple[float, float]:
    period = 60 / ref_bpm
    phase = (beat_zero + ref_offset) / period
    wrapped = (phase + 0.5) % 1.0 - 0.5
    return abs(bpm - ref_bpm) / ref_bpm, abs(wrapped * period)
