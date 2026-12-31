import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from autochart import rules, steps
from autochart.profiles import FIVE, PROFILES
from autochart.smfile import Chart, Note, notes_block, parse_sm, write_sm


def chart_with(*rows: str) -> Chart:
    return Chart(
        "dance-single",
        "autochart",
        "Hard",
        8,
        [Note(Fraction(index, 2), row) for index, row in enumerate(rows)],
    )


class StepTests(unittest.TestCase):
    def test_repeat_requires_consecutive_single_presses(self):
        chart = chart_with("1000", "1001", "1000", "0100", "0001")
        self.assertEqual(rules.check(chart, float).repeat_rate, 0)
        repeated = chart_with("1000", "1000", "0010")
        self.assertEqual(rules.check(repeated, float).repeat_rate, 0.5)

    def test_held_foot_cannot_jump_or_press_again(self):
        for rows in [("2000", "0110", "3000"), ("0200", "0100", "0300")]:
            with self.subTest(rows=rows):
                self.assertGreater(rules.parity_violations(chart_with(*rows).notes), 0)
        self.assertEqual(rules.parity_violations(chart_with("2000", "0010", "3001").notes), 0)

    def test_seeded_footwork_is_bounded(self):
        rng = np.random.default_rng(107)
        beats = np.cumsum(rng.choice([0.25, 0.5, 1, 2, 4], 140))
        strength, sustain = rng.random((2, len(beats)))
        end = float(beats[-1]) + 0.25
        for difficulty in FIVE:
            for seed in range(12):
                with self.subTest(difficulty=difficulty, seed=seed):
                    notes = steps.select(beats, strength, sustain, difficulty, seed, end)
                    chart = Chart("dance-single", "autochart", difficulty, 5, notes)
                    notes_block(chart)
                    np.testing.assert_array_equal([float(beat) for beat in chart.tap_beats], beats)
                    self.assertLessEqual(notes[-1].beat, end)
                    check = rules.check(chart, float)
                    self.assertEqual(check.violations, 0)
                    self.assertLessEqual(check.repeat_rate, 0.20)

    def test_short_sequences_do_not_exceed_repeat_limit(self):
        beats = np.arange(5, dtype=float)
        for seed in range(50):
            notes = steps.select(beats, beats, beats, "Easy", seed, 5)
            chart = Chart("dance-single", "autochart", "Easy", 2, notes)
            self.assertLessEqual(rules.check(chart, float).repeat_rate, 0.20)

    def test_meter_range(self):
        for profile in PROFILES.values():
            self.assertEqual(profile.meter(0), profile.meter_range[0])
            self.assertEqual(profile.meter(100), profile.meter_range[1])


class SimfileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "chart.sm"

    def test_round_trip_across_measures_and_subdivisions(self):
        notes = [
            Note(Fraction(0), "1001"),
            Note(Fraction(1, 3), "0010"),
            Note(Fraction(7, 4), "0200"),
            Note(Fraction(4), "0300"),
            Note(Fraction(12) + Fraction(1, 48), "0001"),
        ]
        chart = Chart("dance-single", "A: B; C // D", "Medium", 6, notes)
        write_sm(self.path, "Test", "Artist", "input.ogg", -0.123456, 127.123456, [chart])
        song = parse_sm(self.path)
        self.assertEqual(song.charts, [chart])
        self.assertEqual(song.offset, -0.123456)
        self.assertEqual(song.bpms, [(0.0, 127.123456)])

    def test_tempo_change_and_stop_share_a_beat(self):
        self.path.write_text(
            "#OFFSET:-0.125;\n#BPMS:0=120,4=60;\n#STOPS:4=0.5;\n", encoding="utf-8"
        )
        song = parse_sm(self.path)
        self.assertEqual(song.beat_to_time(0), 0.125)
        self.assertEqual(song.beat_to_time(4), 2.125)
        self.assertEqual(song.beat_to_time(5), 3.625)

    def test_invalid_or_incomplete_rows_are_rejected(self):
        for rows in [
            (),
            ("0000",),
            ("100",),
            ("1110",),
            ("2000",),
            ("3000",),
            ("2000", "1000", "3000"),
            ("2000", "0101", "3000"),
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                notes_block(chart_with(*rows))

    def test_no_silent_rounding_or_replacement_of_notes(self):
        for beat in (Fraction(-1), Fraction(0), Fraction(1, 5)):
            chart = chart_with("1000")
            chart.notes.append(Note(beat, "0100"))
            with self.subTest(beat=beat), self.assertRaises(ValueError):
                notes_block(chart)

    def test_bad_tempos_rejected(self):
        for tempo in ("0", "-1", "NaN", "inf", "1e100"):
            self.path.write_text(f"#BPMS:0={tempo};", encoding="utf-8")
            with self.subTest(tempo=tempo), self.assertRaises(ValueError):
                parse_sm(self.path)
