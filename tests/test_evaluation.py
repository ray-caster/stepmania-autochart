import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from autochart import audio, dataset, gauge, place
from autochart.profiles import FIVE
from autochart.smfile import Chart, Note, parse_sm, write_sm


class EvaluationTests(unittest.TestCase):
    def test_one_to_one_matching_and_tolerance(self):
        self.assertEqual(gauge.f1([1.0, 1.01], [1.0]), 2 / 3)
        self.assertEqual(gauge.f1([0.025], [0]), 1.0)
        self.assertEqual(gauge.f1([0.026], [0]), 0.0)
        self.assertEqual(gauge.f1([], [1]), 0.0)

    def test_difficulties_have_equal_weight(self):
        result = gauge.Evaluation(
            placement={"Beginner": [0.2], "Challenge": [0.8] * 10},
            baseline={"Beginner": [0.1], "Challenge": [0.3] * 10},
            playable=[True] * 11,
        ).report("dev", "model", "ours", "fold")
        self.assertEqual(result["score"], 0.5)
        self.assertEqual(result["metrics"]["f1_baseline"], 0.2)
        self.assertIsNone(result["metrics"]["sync_acc"])
        self.assertFalse(result["pass"])

    def test_holdout_guard_precedes_dataset_access(self):
        with (
            patch("autochart.dataset.songs", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "sealed"),
        ):
            gauge.run(split="holdout")

    def test_original_split_is_stable_and_applied_before_reading(self):
        self.assertEqual(dataset.split_of("CASE-0"), "dev")
        self.assertEqual(dataset.split_of("case-2"), "train")
        self.assertEqual(dataset.split_of("case-8"), "holdout")
        with tempfile.TemporaryDirectory() as folder:
            pack = Path(folder)
            reserved = pack / "case-8"
            reserved.mkdir()
            (reserved / "skip.sm").write_text("not a simfile", encoding="utf-8")
            with (
                patch("autochart.dataset.parse_sm", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "No usable"),
            ):
                dataset.songs("dev", pack)

    def test_synthetic_development_pack(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            song_dir = root / "case-0"
            song_dir.mkdir()
            signal = np.zeros(22050 * 15, dtype=np.float32)
            signal[::11025] = 0.8
            sf.write(song_dir / "pulses.wav", signal, 22050)
            notes = [Note(Fraction(index), "1000" if index % 2 else "0001") for index in range(29)]
            charts = [Chart("dance-single", "test", name, 5, notes) for name in FIVE]
            path = song_dir / "pulses.sm"
            write_sm(path, "Test", "", "pulses.wav", 0, 120, charts)
            song = parse_sm(path)
            beats, times = place.grid_from_song(song, 15)
            np.testing.assert_array_equal(times[::4], np.arange(30) / 2)
            self.assertEqual(place.labels(charts[0], beats).sum(), 29)
            with patch.object(audio, "CACHE", root / "cache"):
                report = gauge.run(packs=root, tempo_mode="naive")
                baseline = gauge.run(packs=root, placer="baseline", selector="random")
            self.assertEqual(report["metrics"]["sync_acc"], 1.0)
            self.assertEqual(report["metrics"]["charts"], len(FIVE))
            self.assertEqual(baseline["metrics"]["f1_gain"], 0.0)
            self.assertEqual(len(list((root / "cache").glob("*.npz"))), 1)
