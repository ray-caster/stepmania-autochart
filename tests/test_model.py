import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from autochart import place, training
from autochart.model import FEATURE_COUNT, PlacementModel
from autochart.profiles import FIVE


class ModelTests(unittest.TestCase):
    def test_bundled_model_matches_original_classifier(self):
        rows = np.stack(
            [
                np.zeros(FEATURE_COUNT, dtype=np.float32),
                np.arange(FEATURE_COUNT, dtype=np.float32) * 0.1,
            ]
        )
        expected = [
            [0.001431900297917922, 0.3225455669296374],
            [0.0008649646384270493, 0.4427809511800392],
            [0.0010910689785459651, 0.2455474850516194],
            [0.0018966421529628525, 0.19117813800343494],
            [0.004220377568044534, 0.15374097497633013],
        ]
        model = PlacementModel.load()
        for index, difficulty in enumerate(FIVE):
            with self.subTest(difficulty=difficulty):
                np.testing.assert_allclose(
                    model.probabilities(rows, index), expected[index], rtol=1e-12, atol=1e-14
                )

    def test_round_trip_fitted_trees_and_categorical_splits(self):
        rng = np.random.default_rng(107)
        rows = rng.normal(size=(240, FEATURE_COUNT)).astype(np.float32)
        data = np.vstack([place.with_diff(rows, i) for i in range(len(FIVE))])
        labels = (data[:, 0] + data[:, 6] * 0.3 + data[:, -1] > 2).astype(np.uint8)
        fitted = HistGradientBoostingClassifier(
            max_iter=6,
            max_leaf_nodes=8,
            categorical_features=[FEATURE_COUNT],
            random_state=7,
        ).fit(data, labels)
        model = training.export_model(fitted)
        self.assertTrue((model.category_mask >= 0).any())
        self.assertTrue(((model.feature > 0) & (model.category_mask == -1)).any())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            model.save(path)
            with self.assertRaises(FileExistsError):
                model.save(path)
            saved = PlacementModel.load(path)
            training.verify_export(fitted, saved, rows)

    def test_malformed_data_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.npz"
            np.savez(path, roots=np.array([{}], dtype=object))
            with self.assertRaisesRegex(ValueError, "Invalid placement model"):
                PlacementModel.load(path)
        model = PlacementModel.load()
        with self.assertRaisesRegex(ValueError, "branches"):
            replace(model, left=np.zeros_like(model.left))
        with self.assertRaisesRegex(ValueError, "features"):
            model.probabilities(np.zeros((1, 23)), 0)
        with self.assertRaisesRegex(ValueError, "difficulty"):
            model.probabilities(np.zeros((1, FEATURE_COUNT)), 5)
