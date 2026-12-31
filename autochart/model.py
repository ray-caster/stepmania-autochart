from dataclasses import dataclass, fields
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numba import njit

from .profiles import FIVE

MODEL = Path(__file__).with_name("placer.npz")
FEATURE_COUNT = 28


@njit(cache=True, boundscheck=True)
def _scores(inputs, difficulty, roots, feature, left, right, threshold, category_mask, value, bias):
    scores = np.empty(len(inputs), dtype=np.float64)
    for row in range(len(inputs)):
        total = bias
        for root in roots:
            node = root
            while feature[node] >= 0:
                if category_mask[node] >= 0:
                    go_left = (category_mask[node] & (1 << difficulty)) != 0
                else:
                    go_left = inputs[row, feature[node]] <= threshold[node]
                node = left[node] if go_left else right[node]
            total += value[node]
        scores[row] = total
    return scores


@dataclass(frozen=True)
class PlacementModel:
    roots: np.ndarray
    feature: np.ndarray
    left: np.ndarray
    right: np.ndarray
    threshold: np.ndarray
    category_mask: np.ndarray
    value: np.ndarray
    bias: float

    def __post_init__(self):
        indices = (self.roots, self.feature, self.left, self.right, self.category_mask)
        if any(array.dtype.kind != "i" or array.ndim != 1 for array in indices):
            raise ValueError("Placement model indices must be signed integer vectors")
        if not np.isfinite(self.bias) or any(
            array.dtype != np.float64 or not np.isfinite(array).all()
            for array in (self.threshold, self.value)
        ):
            raise ValueError("Invalid placement model scores")
        size = len(self.feature)
        branches = np.flatnonzero(self.feature >= 0)
        if not len(self.roots) or np.any((self.roots < 0) | (self.roots >= size)):
            raise ValueError("Invalid placement model roots")
        for array in (
            self.feature,
            self.left,
            self.right,
            self.threshold,
            self.category_mask,
            self.value,
        ):
            if array.shape != (size,):
                raise ValueError("Inconsistent placement model arrays")
        for child in (self.left, self.right):
            if np.any((child[branches] <= branches) | (child[branches] >= size)):
                raise ValueError("Invalid placement model branches")
        if np.any((self.feature < -1) | (self.feature >= FEATURE_COUNT)):
            raise ValueError("Invalid placement model feature index")

    @classmethod
    def load(cls, path: Path = MODEL):
        try:
            with np.load(path, allow_pickle=False) as data:
                arrays = {field.name: data[field.name] for field in fields(cls)}
            arrays["bias"] = float(arrays["bias"].item())
            return cls(**arrays)
        except (KeyError, ValueError, TypeError, BadZipFile, EOFError) as error:
            raise ValueError(f"Invalid placement model: {path.name}") from error

    def save(self, path: Path) -> None:
        arrays = {field.name: getattr(self, field.name) for field in fields(self)}
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)

    def probabilities(self, inputs: np.ndarray, difficulty: int) -> np.ndarray:
        if not 0 <= difficulty < len(FIVE):
            raise ValueError("Unknown difficulty index")
        if inputs.ndim != 2 or inputs.shape[1] != FEATURE_COUNT or not np.isfinite(inputs).all():
            raise ValueError(f"Expected {FEATURE_COUNT} finite audio and grid features per row")
        scores = _scores(
            inputs,
            difficulty,
            self.roots,
            self.feature,
            self.left,
            self.right,
            self.threshold,
            self.category_mask,
            self.value,
            self.bias,
        )
        return 1 / (1 + np.exp(-scores))
