import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from autochart.make import _safe, main, make
from autochart.smfile import parse_sm


def pulses(seconds=24, bpm=137, delay=0.31):
    rng = np.random.default_rng(42)
    rate = 22050
    signal = np.zeros(round(seconds * rate), dtype=np.float32)
    for index, time in enumerate(np.arange(delay, seconds - 0.03, 60 / bpm)):
        start = round(time * rate)
        burst = rng.uniform(-1, 1, 512) * np.exp(-np.arange(512) / 100)
        signal[start : start + 512] = burst * (0.65 if index % 4 else 1)
    return signal


class GenerationTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.output = self.root / "Songs" / "Local"
        self.audio = self.root / "pulses.wav"
        sf.write(self.audio, pulses(), 22050)

    def generate(self, **options):
        return make(self.audio, self.output, verbose=False, **options)

    def test_timing_and_hold_ends(self):
        song = parse_sm(self.generate())
        self.assertEqual(
            [chart.diff for chart in song.charts],
            ["Beginner", "Easy", "Medium", "Hard", "Challenge"],
        )
        self.assertAlmostEqual(song.bpms[0][1], 137, delta=0.2)
        self.assertAlmostEqual(song.offset, -0.31, delta=0.015)
        for chart in song.charts:
            self.assertEqual(chart.stype, "dance-single")
            self.assertTrue(chart.notes)
            for note in chart.notes:
                self.assertLessEqual(song.beat_to_time(float(note.beat)), 24)
        self.assertEqual(song.music.read_bytes(), self.audio.read_bytes())

    def test_short_track(self):
        sf.write(self.audio, pulses(6), 22050)
        song = parse_sm(self.generate())
        self.assertEqual(len(song.charts), 5)
        self.assertTrue(all(chart.notes for chart in song.charts))

    def test_silence_rejected_without_writing(self):
        sf.write(self.audio, np.zeros(12 * 22050), 22050)
        with self.assertRaisesRegex(ValueError, "silent|silence"):
            self.generate()
        self.assertFalse(self.output.exists())

    def test_empty_and_tiny_inputs(self):
        for size in (0, 3000):
            with self.subTest(size=size):
                sf.write(self.audio, np.ones(size), 22050)
                with self.assertRaisesRegex(ValueError, "short|seconds|empty"):
                    self.generate()
                self.assertFalse(self.output.exists())

    def test_existing_folder_is_untouched(self):
        target = self.output / "pulses"
        target.mkdir(parents=True)
        existing = target / "pulses.sm"
        existing.write_text("my hand edits", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.generate()
        self.assertEqual(existing.read_text(encoding="utf-8"), "my hand edits")
        self.assertEqual(list(target.iterdir()), [existing])

    def test_title_cannot_escape_the_pack(self):
        chart = self.generate(title="..")
        self.assertEqual(chart.resolve().parent.parent, self.output.resolve())

    def test_arbitrary_metadata_survives_roundtrip(self):
        title = "A: test; #BPMS:0=0; // end"
        artist = "Ada \\ Bea: A/B // C"
        song = parse_sm(self.generate(title=title, artist=artist))
        self.assertEqual(song.tags["TITLE"], title)
        self.assertEqual(song.tags["ARTIST"], artist)
        self.assertTrue(song.music.is_file())
        self.assertEqual(len(song.bpms), 1)

    def test_flac_becomes_playable_wav(self):
        self.audio = self.root / "lossless.flac"
        sf.write(self.audio, pulses(12), 22050)
        original = self.audio.read_bytes()
        song = parse_sm(self.generate())
        self.assertEqual(song.music.suffix, ".wav")
        self.assertEqual(sf.info(song.music).subtype, "PCM_16")
        self.assertEqual(self.audio.read_bytes(), original)
        np.testing.assert_array_equal(sf.read(song.music)[0], sf.read(self.audio)[0])

    def test_seeded_output_and_manual_timing(self):
        options = {"seed": 82, "bpm": 150.125, "offset": -0.310, "artist": "Test"}
        first = self.generate(**options)
        second = make(self.audio, self.root / "other", verbose=False, **options)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        song = parse_sm(first)
        self.assertEqual(song.bpms, [(0.0, 150.125)])
        self.assertEqual(song.beat_to_time(0), 0.310)
        other = self.generate(title="Different seed", **{**options, "seed": 73})
        changed = parse_sm(other)
        self.assertNotEqual(song.charts, changed.charts)
        self.assertEqual([c.tap_beats for c in song.charts], [c.tap_beats for c in changed.charts])

    def test_positive_offset_skips_notes_before_audio(self):
        song = parse_sm(self.generate(bpm=120, offset=0.8))
        self.assertEqual(song.offset, 0.8)
        for chart in song.charts:
            self.assertGreaterEqual(song.beat_to_time(float(chart.notes[0].beat)), 0.0)

    def test_readback_failure_publishes_no_folder(self):
        with (
            patch("autochart.make.parse_sm", side_effect=ValueError("read-back failed")),
            self.assertRaisesRegex(ValueError, "read-back failed"),
        ):
            self.generate(bpm=137, offset=-0.31)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_cli_errors_are_actionable(self):
        for options, message in [
            (["--bpm", "0"], "BPM"),
            (["--bpm", "nan"], "BPM"),
            (["--offset", "inf"], "Offset"),
            (["--offset", "-35"], "Offset"),
            (["--seed", "-1"], "Seed"),
        ]:
            stderr = io.StringIO()
            with self.subTest(options=options), contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as exit_status:
                    main([str(self.audio), str(self.output), *options])
                self.assertEqual(exit_status.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())
                self.assertFalse(self.output.exists())

    def test_missing_and_broken_audio(self):
        self.audio = self.root / "missing.ogg"
        with self.assertRaisesRegex(FileNotFoundError, "No such audio file"):
            self.generate()
        self.audio.write_bytes(b"not an audio stream")
        with self.assertRaisesRegex(ValueError, "decode"):
            self.generate()
        self.assertFalse(self.output.exists())

    def test_nonfinite_samples(self):
        signal = pulses(5)
        signal[7000] = np.nan
        sf.write(self.audio, signal, 22050, subtype="FLOAT")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.generate()

    def test_cross_platform_folder_names(self):
        for original in (
            "..",
            ".",
            " ",
            "NUL",
            "COn.wav",
            "aux .wav",
            "LPT1",
            "a/b\\c",
            "trailing. ",
        ):
            with self.subTest(original=original):
                clean = _safe(original)
                self.assertTrue(clean)
                self.assertNotIn(
                    clean.lower().split(".")[0].strip(), {"", "con", "aux", "nul", "lpt1"}
                )
                self.assertNotRegex(clean, r'[<>:"/\\|?*;#]|[. ]$')
        self.assertEqual(_safe("Café — 夏"), "Café — 夏")
        self.assertLessEqual(len(_safe("夏" * 1000).encode()), 90)
