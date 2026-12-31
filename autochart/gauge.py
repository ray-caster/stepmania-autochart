import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from statistics import mean

import numpy as np
import soundfile as sf

from . import audio, dataset, place, rules, steps, tempo
from .model import MODEL, PlacementModel
from .profiles import FIVE, PROFILES
from .smfile import Chart, Note

TOLERANCE = 0.025


def f1(predicted: np.ndarray, reference: np.ndarray, tolerance: float = TOLERANCE) -> float:
    predicted, reference = np.sort(predicted), np.sort(reference)
    left = right = matches = 0
    while left < len(predicted) and right < len(reference):
        difference = predicted[left] - reference[right]
        if abs(difference) <= tolerance:
            matches += 1
            left += 1
            right += 1
        elif difference < 0:
            left += 1
        else:
            right += 1
    return 2 * matches / (len(predicted) + len(reference)) if matches else 0.0


def _random_arrows(beats: np.ndarray, difficulty: str, seed: int) -> list[Note]:
    rng = np.random.default_rng(seed)
    notes = []
    for beat in beats:
        count = 2 if rng.random() < PROFILES[difficulty].jump_rate else 1
        row = list("0000")
        for panel in rng.choice(4, count, replace=False):
            row[panel] = "1"
        notes.append(Note(Fraction(float(beat)), "".join(row)))
    return notes


@dataclass
class Evaluation:
    sync: list[bool] = field(default_factory=list)
    playable: list[bool] = field(default_factory=list)
    placement: dict[str, list[float]] = field(default_factory=dict)
    baseline: dict[str, list[float]] = field(default_factory=dict)

    def report(self, split: str, placer: str, selector: str, tempo_mode: str) -> dict:
        if not self.playable:
            raise ValueError("No charts matched the five supported difficulties")
        per = {name: mean(scores) for name, scores in self.placement.items()}
        base = {name: mean(scores) for name, scores in self.baseline.items()}
        score, reference = mean(per.values()), mean(base.values())
        sync = mean(self.sync) if self.sync else None
        metrics = {
            "split": split,
            "placer": placer,
            "selector": selector,
            "tempo": tempo_mode,
            "sync_acc": round(sync, 3) if sync is not None else None,
            "sync_n": len(self.sync),
            "f1_mean": round(score, 3),
            "f1_baseline": round(reference, 3),
            "f1_gain": round(score - reference, 3),
            "f1": {name: round(value, 3) for name, value in per.items()},
            "f1_base": {name: round(value, 3) for name, value in base.items()},
            "playable": round(mean(self.playable), 3),
            "charts": len(self.playable),
        }
        passed = (
            sync is not None
            and sync >= 0.8
            and score - reference >= 0.05
            and per.get("Challenge", 0) >= 0.6
            and all(self.playable)
        )
        return {"score": metrics["f1_mean"], "pass": passed, "metrics": metrics}


def run(
    split: str = "dev",
    placer: str = "model",
    selector: str = "ours",
    tempo_mode: str = "fold",
    packs: Path = dataset.PACKS,
    model_path: Path = MODEL,
    allow_holdout: bool = False,
) -> dict:
    if split == "holdout" and not allow_holdout:
        raise ValueError("Holdout is sealed. Use --i-mean-it only for a planned final evaluation")
    model = PlacementModel.load(model_path) if placer == "model" else None
    results = Evaluation()
    for song_index, song in enumerate(dataset.songs(split, packs)):
        feat = audio.features(song.music, cache=True)
        if dataset.constant_tempo(song):
            bpm, zero = tempo.estimate(feat) if tempo_mode == "fold" else (120, 0)
            speed, phase = tempo.sync_error(bpm, zero, song.bpms[0][1], song.offset)
            results.sync.append(speed < 0.005 and phase < TOLERANCE)
        duration = float(feat["dur"])
        beats, times = place.grid_from_song(song, duration)
        rows = place.grid_features(feat, beats, times)
        strength = audio.at_times(feat["env"], times, 2)
        active = place.active_span(feat)
        for index, name in enumerate(FIVE):
            reference = dataset.chart_for(song, name)
            if reference is None:
                continue
            expected = dataset.reference_times(song, reference)
            base = place.baseline(feat, times, name)
            if model is not None:
                chosen = place.place_steps(model, rows, times, active, name)
            elif placer == "baseline":
                chosen = base
            else:
                rng = np.random.default_rng(song_index * 7 + index)
                chosen = np.sort(rng.choice(len(beats), len(base), replace=False))
            results.placement.setdefault(name, []).append(f1(times[chosen], expected))
            results.baseline.setdefault(name, []).append(f1(times[base], expected))
            seed = song_index * len(FIVE) + index
            if selector == "ours":
                notes = steps.select(
                    beats[chosen],
                    strength[chosen],
                    rows[chosen, place.SUSTAIN_COLUMN],
                    name,
                    seed,
                    float(beats[-1]),
                )
            else:
                notes = _random_arrows(beats[chosen], name, seed)
            report = rules.check(
                Chart("dance-single", "autochart", name, 1, notes), song.beat_to_time
            )
            results.playable.append(not report.warnings)
    return results.report(split, placer, selector, tempo_mode)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate step placement on reference timing grids."
    )
    parser.add_argument("--packs", type=Path, default=dataset.PACKS)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--split", choices=dataset.SPLITS, default="dev")
    parser.add_argument("--placer", default="model", choices=["model", "baseline", "random"])
    parser.add_argument("--selector", default="ours", choices=["ours", "random"])
    parser.add_argument("--tempo", default="fold", choices=["fold", "naive"])
    parser.add_argument("--i-mean-it", action="store_true", help="allow a final holdout evaluation")
    args = parser.parse_args(argv)
    try:
        result = run(
            args.split,
            args.placer,
            args.selector,
            args.tempo,
            args.packs,
            args.model,
            args.i_mean_it,
        )
    except (ValueError, OSError, sf.SoundFileError) as error:
        parser.error(str(error))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
