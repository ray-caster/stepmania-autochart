import unittest
from unittest.mock import patch

import numpy as np

from autochart import place, tempo
from autochart.audio import FR, centred_mean


class TimingTests(unittest.TestCase):
    def setUp(self):
        envelope = np.zeros(round(32 * FR))
        indices = np.rint(np.arange(0.125, 32, 0.5) * FR).astype(int)
        envelope[indices] = 1
        self.features = {"env": envelope, "dur": np.array(32)}

    def test_known_tempo_estimates_only_phase(self):
        with patch("autochart.tempo._find_bpm", side_effect=AssertionError):
            bpm, start = tempo.estimate(self.features, bpm=120)
        self.assertEqual(bpm, 120)
        self.assertAlmostEqual(start, 0.125, delta=0.01)

    def test_known_offset_estimates_only_tempo(self):
        with patch("autochart.tempo._beat_zero", side_effect=AssertionError):
            bpm, start = tempo.estimate(self.features, offset=-0.25)
        self.assertAlmostEqual(bpm, 120, delta=0.1)
        self.assertEqual(start, 0.25)

    def test_half_beat_is_200_ms_at_150_bpm(self):
        self.assertAlmostEqual(tempo.sync_error(150, 0.2, 150, 0)[1], 0.2)
        self.assertAlmostEqual(tempo.sync_error(150, 0.4, 150, 0)[1], 0.0)
        self.assertAlmostEqual(tempo.sync_error(150, 0.125, 150, -0.125)[1], 0.0)

    def test_short_convolutions_keep_input_length(self):
        for length in (1, 3, 50, 125):
            for width in (17, 65, 68):
                values = np.arange(length, dtype=float)
                with self.subTest(length=length, width=width):
                    result = centred_mean(values, width)
                    self.assertEqual(len(result), length)
                    if length >= width:
                        standard = np.convolve(values, np.ones(width) / width, mode="same")
                        np.testing.assert_allclose(result, standard)

    def test_grid_preserves_phase_and_clips_to_audio(self):
        beats, times = place.grid_from_tempo(120, -0.31, 3.0)
        self.assertEqual(beats[0], 0.75)
        self.assertAlmostEqual(times[0], 0.065)
        self.assertLessEqual(times[-1], 2.95)
        np.testing.assert_allclose(np.diff(times), 0.125)

    def test_selection_is_stable_and_respects_blocked_slots(self):
        scores = np.array([0.9, 0.9, 0.1, 0.95, 0.8])
        allowed = np.array([True, True, True, False, True])
        np.testing.assert_array_equal(place.pick(scores, 3, 2, allowed), [0, 2, 4])
        self.assertFalse(allowed[3])
