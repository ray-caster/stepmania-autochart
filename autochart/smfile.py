import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from msdparser import MSDParameter, parse_msd

from .audio import EXTENSIONS
from .profiles import FIVE

ROWS_PER_MEASURE = (4, 8, 12, 16, 24, 32, 48, 64, 96, 192)
DIFFICULTIES = {name.lower(): name for name in (*FIVE, "Edit")}


@dataclass(frozen=True, slots=True)
class Note:
    beat: Fraction
    row: str

    @property
    def presses(self) -> tuple[int, ...]:
        return tuple(panel for panel, symbol in enumerate(self.row[:4]) if symbol in "124")


@dataclass
class Chart:
    stype: str
    desc: str
    diff: str
    meter: int
    notes: list[Note]

    @property
    def tap_beats(self) -> list[Fraction]:
        return [note.beat for note in self.notes if note.presses]


@dataclass
class Song:
    path: Path
    tags: dict[str, str]
    offset: float
    bpms: list[tuple[float, float]]
    stops: list[tuple[float, float]]
    charts: list[Chart]

    @property
    def music(self) -> Path | None:
        folder = self.path.parent
        name = self.tags.get("MUSIC", "")
        if name:
            candidate = folder / name
            if candidate.resolve().parent != folder.resolve():
                return None
            if candidate.is_file() and candidate.suffix.lower() in EXTENSIONS:
                return candidate
        choices = [
            path
            for path in folder.iterdir()
            if path.suffix.lower() in EXTENSIONS and path.is_file() and not path.is_symlink()
        ]
        return choices[0] if len(choices) == 1 else None

    def beat_to_time(self, beat: float) -> float:
        seconds = -self.offset
        start = 0.0
        bpm = self.bpms[0][1]
        for position, next_bpm in self.bpms[1:]:
            if position >= beat:
                break
            seconds += (position - start) * 60 / bpm
            start, bpm = position, next_bpm
        seconds += (beat - start) * 60 / bpm
        return seconds + sum(duration for position, duration in self.stops if position < beat)


def _number(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite timing value: {value}")
    return result


def _pairs(value: str) -> list[tuple[float, float]]:
    pairs = []
    for entry in value.split(","):
        if entry.strip():
            beat, amount = entry.split("=", 1)
            pairs.append((_number(beat), _number(amount)))
    return sorted(pairs)


def _parse_chart(parts: tuple[str, ...]) -> Chart:
    if len(parts) != 6:
        raise ValueError("A #NOTES tag must have six fields")
    style, description, difficulty, meter, _, data = (part.strip() for part in parts)
    difficulty = DIFFICULTIES.get(difficulty.lower(), difficulty)
    notes = []
    for measure, body in enumerate(data.split(",")):
        rows = body.split()
        for index, row in enumerate(rows):
            if row.strip("0"):
                beat = 4 * measure + Fraction(4 * index, len(rows))
                notes.append(Note(beat, row))
    return Chart(style, description, difficulty, int(float(meter or "0")), notes)


def parse_sm(path: Path) -> Song:
    tags = {}
    charts = []
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    for param in parse_msd(string=text):
        key = param.key.upper()
        if key == "NOTES":
            charts.append(_parse_chart(param.components[1:]))
        else:
            tags[key] = ":".join(param.components[1:]).strip()
    bpms = _pairs(tags.get("BPMS", ""))
    if not bpms or bpms[0][0] != 0 or any(not 0 < bpm <= 1000 for _, bpm in bpms):
        raise ValueError("Expected positive BPM values starting at beat zero")
    stops = _pairs(tags.get("STOPS") or tags.get("FREEZES", ""))
    if any(duration < 0 for _, duration in stops):
        raise ValueError("Negative stops are unsupported")
    offset = _number(tags.get("OFFSET") or "0")
    return Song(path, tags, offset, bpms, stops, charts)


def _measure_text(rows: dict[Fraction, str]) -> str:
    for count in ROWS_PER_MEASURE:
        if all((position * count / 4).denominator == 1 for position in rows):
            lines = ["0000"] * count
            for position, row in rows.items():
                lines[int(position * count / 4)] = row
            return "\n".join(lines)
    raise ValueError("Note falls outside the StepMania timing grid")


def _measures(notes: list[Note]) -> str:
    if not notes:
        raise ValueError("A chart needs at least one step")
    measures: dict[int, dict[Fraction, str]] = {}
    held = set()
    previous = -1
    for note in notes:
        if note.beat < 0 or note.beat <= previous:
            raise ValueError("Note rows must be unique, ordered and non-negative")
        previous = note.beat
        if len(note.row) != 4 or set(note.row) - set("0123") or note.row == "0000":
            raise ValueError(f"Invalid four-panel row: {note.row}")
        for panel, symbol in enumerate(note.row):
            if symbol == "3":
                if panel not in held:
                    raise ValueError("Hold end has no matching start")
                held.remove(panel)
            elif symbol in "12" and panel in held:
                raise ValueError("Step overlaps an active hold")
        if len(held) + len(note.presses) > 2:
            raise ValueError("Step needs more than two feet")
        held.update(panel for panel, symbol in enumerate(note.row) if symbol == "2")
        measure, position = divmod(note.beat, 4)
        measures.setdefault(measure, {})[position] = note.row
    if held:
        raise ValueError("Hold has no matching end")
    return "\n,\n".join(
        _measure_text(measures.get(index, {})) for index in range(max(measures) + 1)
    )


def notes_block(chart: Chart) -> str:
    fields = (chart.stype, chart.desc, chart.diff, str(chart.meter), "0,0,0,0,0")
    parts = ["NOTES", *(f"\n     {field}" for field in fields), f"\n{_measures(chart.notes)}\n"]
    return str(MSDParameter(parts))


def write_sm(
    path: Path,
    title: str,
    artist: str,
    music: str,
    offset: float,
    bpm: float,
    charts: list[Chart],
    sample_start: float = 0.0,
    sample_length: float = 12.0,
) -> None:
    tags = {
        "TITLE": title,
        "SUBTITLE": "",
        "ARTIST": artist,
        "CREDIT": "autochart",
        "MUSIC": music,
        "OFFSET": f"{offset:.6f}",
        "SAMPLESTART": f"{sample_start:.3f}",
        "SAMPLELENGTH": f"{sample_length:.3f}",
        "SELECTABLE": "YES",
        "BPMS": f"0.000={bpm:.6f}",
        "STOPS": "",
        "BGCHANGES": "",
    }
    header = "\n".join(str(MSDParameter([key, value])) for key, value in tags.items())
    blocks = [header, *(notes_block(chart) for chart in charts)]
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8", newline="\n")
