from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import dataset, place
from .audio import features
from .model import FEATURE_COUNT, PlacementModel
from .profiles import FIVE


def export_model(classifier: HistGradientBoostingClassifier) -> PlacementModel:
    if classifier.n_features_in_ != FEATURE_COUNT + 1 or list(classifier.classes_) != [0, 1]:
        raise ValueError("Expected a binary step classifier with a difficulty column")
    categories = classifier._preprocessor.named_transformers_["encoder"].categories_[0]
    if not np.array_equal(categories, np.arange(len(FIVE))):
        raise ValueError("The training split needs all five difficulties")
    trees = [tree for (tree,) in classifier._predictors]
    sizes = np.array([len(tree.nodes) for tree in trees], dtype=np.int32)
    roots = np.cumsum(sizes, dtype=np.int32) - sizes
    nodes = np.concatenate([tree.nodes for tree in trees])
    offsets = np.repeat(roots, sizes)
    masks = np.full(len(nodes), -1, dtype=np.int16)
    for root, tree in zip(roots, trees, strict=True):
        categorical = np.flatnonzero(tree.nodes["is_categorical"])
        if np.any(tree.nodes["feature_idx"][categorical] != 0):
            raise ValueError("Expected difficulty as the first transformed feature")
        splits = tree.nodes["bitset_idx"][categorical]
        masks[root + categorical] = tree.raw_left_cat_bitsets[splits, 0]
    feature = np.maximum(nodes["feature_idx"] - 1, 0)
    feature[nodes["is_leaf"].astype(bool)] = -1
    return PlacementModel(
        roots=roots,
        feature=feature.astype(np.int16),
        left=nodes["left"].astype(np.int32) + offsets,
        right=nodes["right"].astype(np.int32) + offsets,
        threshold=nodes["num_threshold"].copy(),
        category_mask=masks,
        value=nodes["value"].copy(),
        bias=float(classifier._baseline_prediction.item()),
    )


def verify_export(classifier, model: PlacementModel, rows: np.ndarray) -> None:
    for index in range(len(FIVE)):
        original = classifier.predict_proba(place.with_diff(rows, index))[:, 1]
        np.testing.assert_allclose(
            model.probabilities(rows, index), original, rtol=1e-12, atol=1e-14
        )


def training_rows(packs: Path):
    inputs, labels = [], []
    for song in dataset.songs("train", packs):
        audio = features(song.music, cache=True)
        beats, times = place.grid_from_song(song, float(audio["dur"]))
        rows = place.grid_features(audio, beats, times)
        for index, difficulty in enumerate(FIVE):
            chart = dataset.chart_for(song, difficulty)
            if chart is not None:
                inputs.append(place.with_diff(rows, index))
                labels.append(place.labels(chart, beats))
    if not inputs:
        raise ValueError(f"No training charts found under {packs}")
    return np.vstack(inputs), np.concatenate(labels)


def train(packs: Path, output: Path) -> None:
    rows, labels = training_rows(packs)
    classifier = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.06,
        max_leaf_nodes=63,
        min_samples_leaf=80,
        l2_regularization=1.0,
        random_state=0,
        categorical_features=[FEATURE_COUNT],
    )
    classifier.fit(rows, labels)
    model = export_model(classifier)
    verify_export(classifier, model, rows[:: max(len(rows) // 2048, 1), :-1])
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    print(f"Saved {len(model.roots)} trees trained on {len(rows):,} rows to {output}")
