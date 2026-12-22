from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
from sklearn.metrics import pairwise_distances_argmin_min

from ..api.typing import ArrayLike, NDArray
from ..exceptions import SurveyError, ValidationError


class SpatialBlockKFold:
    """Split sites by square blocks, to test a model in new areas.

    Near sites look alike. With a random split, the model is tested
    beside the sites it knows, and its score can be too good. Here, a
    whole block is either in the training set or in the test set.

    Parameters
    ----------
    n_splits : int, default=5
        Number of folds.
    block_size : float
        Side of a block, in the unit of the coordinates (usually m).
        Use the distance at which you want to predict, or more.
    buffer : float, default=0
        Also remove the training sites that are nearer than this to a
        test site.

    Notes
    -----
    Give the coordinates in ``groups``, two columns in a projected
    system such as UTM. Longitude and latitude are refused, because
    one degree is not the same distance in both directions.

    Examples
    --------
    >>> import watex as wx
    >>> from sklearn.model_selection import cross_val_score
    >>> X, y = wx.datasets.load_bagoue(return_X_y=True)
    >>> cv = wx.SpatialBlockKFold(block_size=10_000)
    >>> places = X[["easting", "northing"]]
    >>> train, test = next(cv.split(X, groups=places))
    >>> len(train), len(test)
    (344, 87)
    """

    def __init__(
        self,
        n_splits: int = 5,
        *,
        block_size: float,
        buffer: float = 0.0,
    ) -> None:
        if not 0 < block_size < np.inf:
            raise ValidationError(
                f"`block_size` must be greater than zero, got "
                f"{block_size!r}."
            )
        if not 0 <= buffer < np.inf:
            raise ValidationError(
                f"`buffer` must be zero or more, got {buffer!r}."
            )
        self.n_splits = n_splits
        self.block_size = block_size
        self.buffer = buffer

    def __repr__(self) -> str:
        return (
            f"SpatialBlockKFold(n_splits={self.n_splits}, "
            f"block_size={self.block_size:g}, buffer={self.buffer:g})"
        )

    def get_n_splits(
        self, X: Any = None, y: Any = None, groups: Any = None
    ) -> int:
        """Return the number of folds."""
        return self.n_splits

    def split(
        self, X: Any, y: Any = None, groups: ArrayLike | None = None
    ) -> Iterator[tuple[NDArray, NDArray]]:
        """Yield the rows of the training and test sets of each fold.

        Parameters
        ----------
        X, y : array-like
            Features and target. Only their length is used.
        groups : array-like of shape (n_sites, 2)
            Coordinates of the sites.
        """
        places = check_places(groups)
        cells = np.floor(
            (places - places.min(axis=0)) / self.block_size
        )
        blocks = np.unique(cells, axis=0, return_inverse=True)[1]
        blocks = blocks.ravel()
        count = blocks.max() + 1
        if count < self.n_splits:
            raise SurveyError(
                f"Blocks of {self.block_size:g} give only {count} "
                f"block(s) for {self.n_splits} folds. Use smaller "
                "blocks or fewer folds."
            )
        fold_of = _share_out(np.bincount(blocks), self.n_splits)[
            blocks
        ]
        for fold in range(self.n_splits):
            train = np.flatnonzero(fold_of != fold)
            test = np.flatnonzero(fold_of == fold)
            if self.buffer:
                near = pairwise_distances_argmin_min(
                    places[train], places[test]
                )[1]
                train = train[near >= self.buffer]
                if not train.size:
                    raise SurveyError(
                        f"A buffer of {self.buffer:g} leaves no "
                        "training site. Use a smaller one."
                    )
            yield train, test


def _share_out(sizes: NDArray, n_folds: int) -> NDArray[np.int64]:
    """Give each block, largest first, to the lightest fold.

    ``GroupKFold`` of scikit-learn 1.6 does the same, but blocks of
    equal size change place from one processor to another.
    """
    weight = np.zeros(n_folds)
    fold_of = np.zeros(len(sizes), dtype=np.int64)
    for block in np.argsort(sizes, kind="stable")[::-1]:
        fold_of[block] = np.argmin(weight)
        weight[fold_of[block]] += sizes[block]
    return fold_of


def check_places(places: ArrayLike | None) -> NDArray[np.float64]:
    """Return coordinates in metres as an array of two columns."""
    if places is None:
        raise ValidationError(
            "Give the coordinates of the sites, for example "
            "groups=X[['easting', 'northing']]."
        )
    try:
        out = np.asarray(places, dtype=float)
    except (TypeError, ValueError):
        raise SurveyError("Coordinates must be numbers.") from None
    if out.ndim != 2 or out.shape[1] != 2:
        raise SurveyError(
            "Coordinates need two columns, easting and northing. Got "
            f"the shape {out.shape}."
        )
    if not np.isfinite(out).all():
        raise SurveyError(
            f"{(~np.isfinite(out).all(axis=1)).sum()} site(s) have no "
            "coordinates."
        )
    names = {
        str(n).lower()[:3] for n in getattr(places, "columns", [])
    }
    if names & {"lon", "lat"}:
        raise SurveyError(
            "Longitude and latitude are not distances. Convert them "
            "with watex.utils.geo.to_utm."
        )
    return out
