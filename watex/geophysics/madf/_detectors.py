"""The three detectors of MADF, their search and their threshold."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold, ParameterSampler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from ...api.progress import current_tracker
from ...api.typing import NDArray

#: Names of the detectors, and what the figures call them.
DETECTORS = {
    "forest": "Isolation forest",
    "svm": "One-class SVM",
    "neighbors": "Local outlier factor",
}
#: Values that a search tries, those of the paper.
_GRID: dict[str, dict[str, list[Any]]] = {
    "forest": {
        "n_estimators": [100, 200, 300],
        "max_samples": [0.5, 0.75, 1.0],
        "max_features": [1, 2, 3],
    },
    "svm": {
        "kernel": ["rbf", "poly", "sigmoid"],
        "gamma": [0.1, 0.01, 0.001, "scale"],
        "nu": [0.001, 0.05, 0.1],
    },
    "neighbors": {"n_neighbors": [5, 15, 20, 30]},
}
_FOLDS = 5
_PERCENTILE = 95


def make_detector(
    name: str, options: Mapping[str, Any], share: float, seed: Any
) -> Any:
    """Return one detector, not fitted yet."""
    if name == "forest":
        usual = {"n_estimators": 300, "max_samples": 0.5}
        return IsolationForest(**usual | options, random_state=seed)
    if name == "svm":
        return OneClassSVM(**{"nu": share} | options)
    return LocalOutlierFactor(**options, novelty=True)


def rate(detector: Any, features: NDArray, *, own: bool) -> NDArray:
    """Return how unusual each point is, more for a stranger one.

    ``own`` tells that these points are those of ``fit``: a point is
    then not one of its own neighbors.
    """
    if own and isinstance(detector, LocalOutlierFactor):
        return -detector.negative_outlier_factor_
    return -np.ravel(detector.score_samples(features))


@dataclass
class Detectors:
    """The three fitted detectors, and the range of their scores."""

    models: dict[str, Any]
    options: dict[str, dict[str, Any]]
    low: NDArray
    high: NDArray
    limits: NDArray

    @classmethod
    def fit(
        cls,
        features: NDArray,
        own: Mapping[str, dict[str, Any]],
        share: float,
        tune: int,
        seed: np.random.RandomState,
    ) -> Detectors:
        """Fit them, after a search if ``tune`` is not 0.

        ``own`` has the settings of the user, which always win.
        """
        state = int(seed.randint(2**31 - 1))
        options = {name: own.get(name, {}) for name in DETECTORS}

        def build() -> dict[str, Any]:
            return {
                name: make_detector(
                    name,
                    _possible(name, options, features, share),
                    share,
                    state,
                ).fit(features)
                for name in DETECTORS
            }

        models = build()
        if tune:
            raw = [
                rate(m, features, own=True) for m in models.values()
            ]
            votes = count_votes(np.column_stack(raw), share)
            found = _search(features, votes >= 2, share, tune, state)
            options = {n: found[n] | options[n] for n in DETECTORS}
            models = build()
        raw = np.column_stack(
            [rate(m, features, own=True) for m in models.values()]
        )
        return cls(
            models,
            {
                n: _possible(n, options, features, share)
                for n in DETECTORS
            },
            raw.min(axis=0),
            raw.max(axis=0),
            np.quantile(raw, 1 - share, axis=0),
        )

    def score(
        self, features: NDArray, *, own: bool = False
    ) -> tuple[NDArray, NDArray]:
        """Return the scores from 0 to 1, and the votes."""
        raw = np.column_stack(
            [rate(m, features, own=own) for m in self.models.values()]
        )
        width = np.maximum(self.high - self.low, 1e-12)
        return (
            np.clip((raw - self.low) / width, 0, 1),
            raw > self.limits,
        )


def count_votes(raw: NDArray, share: float) -> NDArray:
    """Count the detectors that put a point in their first ones."""
    return (raw > np.quantile(raw, 1 - share, axis=0)).sum(axis=1)


def _possible(
    name: str,
    options: Mapping[str, dict[str, Any]],
    features: NDArray,
    share: float,
) -> dict[str, Any]:
    """Choose the number of neighbors that suits the line.

    An anomaly with more points than the neighbors looks usual to
    each of its points, so count twice the points that can be unusual.
    """
    chosen = dict(options[name])
    if name == "neighbors":
        most = max(2, len(features) // 3)
        usual = max(20, round(2 * share * len(features)))
        chosen["n_neighbors"] = min(
            chosen.get("n_neighbors", usual), most
        )
    return chosen


def _search(
    features: NDArray,
    votes: NDArray,
    share: float,
    count: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Return the options that agree best with the votes.

    Each choice is judged on points that it did not see: the area
    under the ROC curve, with the votes of the three detectors as the
    truth.
    """
    if not 0 < votes.sum() < len(votes):
        return {name: {} for name in DETECTORS}
    folds = list(
        KFold(_FOLDS, shuffle=True, random_state=seed).split(features)
    )
    tries = [
        (name, choice)
        for name, grid in _GRID.items()
        for choice in _sample(name, grid, features, share, count, seed)
    ]
    best: dict[str, tuple[float, dict[str, Any]]] = {}
    for name, choice in current_tracker().loop(
        tries, "settings", len(tries)
    ):
        found = []
        for known, hidden in folds:
            if len(np.unique(votes[hidden])) < 2:
                continue
            model = make_detector(name, choice, share, seed)
            model.fit(features[known])
            guess = rate(model, features[hidden], own=False)
            found.append(roc_auc_score(votes[hidden], guess))
        mean = float(np.mean(found)) if found else 0.0
        if name not in best or mean > best[name][0]:
            best[name] = mean, choice
    return {name: choice for name, (_, choice) in best.items()}


def _sample(
    name: str,
    grid: dict[str, list[Any]],
    features: NDArray,
    share: float,
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    grid = dict(grid)
    if name == "neighbors":
        usual = _possible(name, {name: {}}, features, share)
        most = usual["n_neighbors"]
        few = {min(n, most) for n in grid["n_neighbors"]}
        grid["n_neighbors"] = sorted({*few, most})
    size = int(np.prod([len(v) for v in grid.values()]))
    return list(
        ParameterSampler(grid, min(count, size), random_state=seed)
    )


def judge(guess: NDArray, truth: NDArray) -> dict[str, float]:
    """Compare what was found with what is known."""
    found = guess[truth].mean() if truth.any() else np.nan
    alarms = guess[~truth].mean() if (~truth).any() else np.nan
    return {
        "sensitivity": float(found),
        "specificity": float(1 - alarms),
        "youden": float(found - alarms),
    }


def find_threshold(
    score: NDArray,
    votes: NDArray,
    rule: str | float,
    cost: tuple[float, float],
) -> float:
    """Return the score above which a point is an anomaly."""
    if not isinstance(rule, str):
        return float(rule)
    if rule == "percentile" or not 0 < votes.sum() < len(votes):
        return float(np.percentile(score, _PERCENTILE))
    alarms, found, limit = roc_curve(
        votes, score, drop_intermediate=False
    )
    if rule == "youden":
        gain = found - alarms
    else:
        wrong, missed = cost
        gain = -(
            wrong * alarms * (~votes).sum()
            + missed * (1 - found) * votes.sum()
        )
    best = int(np.argmax(gain))
    # The curve gives a limit that belongs to the anomalies. Go down
    # to the middle of the gap under it.
    under = score[score < limit[best]]
    top = min(limit[best], score.max())
    return float((top + under.max()) / 2 if len(under) else top)
