import argparse
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path

import soundfile as sf

from . import audio as sound
from . import place, rules, steps, tempo
from .model import MODEL, PlacementModel
from .profiles import FIVE, PROFILES
from .smfile import Chart, parse_sm, write_sm


def _metadata(value: str) -> str:
    return re.sub(r"[\x00-\x1f\x7f]+", " ", value).strip()


def _safe(name: str) -> str:
    clean = re.sub(r'[<>:"/\\|?*;#\x00-\x1f\x7f]', "_", name)
    clean = clean.strip(" .").encode("utf-8")[:90].decode("utf-8", errors="ignore").rstrip(" .")
    if re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[0-9¹²³]", clean.split(".")[0].strip(), re.I):
        clean = "_" + clean
    return clean or "song"


def _charts(
    features: sound.Features, bpm: float, beat_zero: float, seed: int, model: PlacementModel
) -> tuple[list[Chart], list[rules.Check]]:
    duration = float(features["dur"])
    beats, times = place.grid_from_tempo(bpm, beat_zero, duration)
    rows = place.grid_features(features, beats, times)
    strength = sound.at_times(features["env"], times, 2)
    active = place.active_span(features)
    charts, checks = [], []

    def seconds(beat: float) -> float:
        return beat_zero + beat * 60 / bpm

    for index, difficulty in enumerate(FIVE):
        chosen = place.place_steps(model, rows, times, active, difficulty)
        if not len(chosen):
            raise ValueError("No steps fit the active audio. Check the tempo and offset")
        notes = steps.select(
            beats[chosen],
            strength[chosen],
            rows[chosen, place.SUSTAIN_COLUMN],
            difficulty,
            seed=seed * len(FIVE) + index,
            end_beat=(duration - beat_zero) * bpm / 60,
        )
        chart = Chart("dance-single", "autochart", difficulty, 1, notes)
        result = rules.check(chart, seconds)
        chart.meter = PROFILES[difficulty].meter(result.nps)
        charts.append(chart)
        checks.append(result)
    return charts, checks


def _verify(
    path: Path, title: str, artist: str, music: str, bpm: float, offset: float, charts: list[Chart]
) -> None:
    song = parse_sm(path)
    if (
        song.charts != charts
        or [chart.diff for chart in song.charts] != list(FIVE)
        or song.tags.get("TITLE") != title
        or song.tags.get("ARTIST") != artist
        or song.tags.get("MUSIC") != music
        or song.music != path.parent / music
        or len(song.bpms) != 1
        or abs(song.bpms[0][1] - bpm) > 1e-6
        or abs(song.offset - offset) > 1e-6
    ):
        raise ValueError("Generated chart failed the .sm read-back check")


def _require_new(folder: Path) -> None:
    if os.path.lexists(folder):
        raise FileExistsError(
            f"Output already exists: {folder}. Choose another --title or pack folder"
        )


def make(
    audio: Path,
    outdir: Path,
    title: str | None = None,
    artist: str = "",
    seed: int = 0,
    verbose: bool = True,
    *,
    bpm: float | None = None,
    offset: float | None = None,
    model_path: Path = MODEL,
) -> Path:
    source = Path(audio)
    title = _metadata(title or source.stem) or "song"
    artist = _metadata(artist)
    folder = Path(outdir) / _safe(title)
    _require_new(folder)
    if seed < 0:
        raise ValueError("Seed must be a non-negative integer")
    tempo.validate(bpm, offset)
    model = PlacementModel.load(model_path)
    features = sound.features(source)
    duration = float(features["dur"])
    bpm, beat_zero = tempo.estimate(features, bpm, offset)
    charts, checks = _charts(features, bpm, beat_zero, seed, model)
    start, end = place.active_span(features)
    sample_length = min(12.0, duration)
    sample_start = min(start + 0.4 * (end - start), duration - sample_length)
    filename = folder.name + ".sm"
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".autochart-") as staging:
        pending = Path(staging) / "song"
        pending.mkdir()
        music = sound.write_music(source, pending, _safe(source.stem))
        path = pending / filename
        write_sm(path, title, artist, music, -beat_zero, bpm, charts, sample_start, sample_length)
        _verify(path, title, artist, music, bpm, -beat_zero, charts)
        _require_new(folder)
        pending.rename(folder)
    if verbose:
        print(f"{source.name}  {bpm:.3f} BPM  offset {-beat_zero:+.6f} s  {duration:.1f} s audio")
        for chart, check in zip(charts, checks, strict=True):
            status = "ok" if not check.warnings else "review: " + ", ".join(check.warnings)
            print(
                f"{chart.diff:10} meter {chart.meter:2}  {check.steps:4} steps  "
                f"{check.nps:.2f} steps/s  {status}"
            )
        print(f"Wrote {folder / filename}")
    return folder / filename


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="autochart",
        description="Turn one constant-tempo recording into five four-panel StepMania charts.",
    )
    parser.add_argument("audio", type=Path, help="MP3, OGG, WAV or FLAC recording")
    parser.add_argument("outdir", type=Path, help="pack directory, for example Songs/Local")
    parser.add_argument(
        "--title", help="song title and new folder name (default: audio filename stem)"
    )
    parser.add_argument("--artist", default="", help="artist shown in StepMania")
    parser.add_argument(
        "--seed", type=int, default=0, help="non-negative arrow selection seed (default: 0)"
    )
    parser.add_argument("--bpm", type=float, help="use a known tempo instead of estimating it")
    parser.add_argument(
        "--offset",
        type=float,
        help="StepMania #OFFSET in seconds (-0.310 starts beat zero 310 ms in)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL,
        help="local .npz from train_placer.py (default: bundled model)",
    )
    args = parser.parse_args(argv)
    try:
        make(
            args.audio,
            args.outdir,
            args.title,
            args.artist,
            args.seed,
            bpm=args.bpm,
            offset=args.offset,
            model_path=args.model,
        )
    except (ValueError, OSError, sf.SoundFileError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
