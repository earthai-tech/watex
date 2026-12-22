from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import balanced_accuracy_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.utils import (
    check_consistent_length,
    check_random_state,
    column_or_1d,
)
from sklearn.utils.multiclass import check_classification_targets

from ..api.progress import current_tracker
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray
from ..decorators import with_docs
from ..exceptions import ValidationError, WatexWarning
from ._models import _DOCS, GroundwaterClassifier

# Numbers of groups that "auto" compares, and the layers it uses.
_AUTO = range(2, 9)
_AUTO_LAYERS = 2000

_MXS_DOCS = _DOCS | {
    "layers": """
        X : DataFrame or array-like of shape (n_layers, n_features)
            Logging data. Text columns, such as the strata, work.
            Missing values are replaced by the usual one.
        """,
}


_PAPER = Reference(
    authors=(
        "Kouadio, Kouao Laurent",
        "Liu, Jianxin",
        "Liu, Wenxiang",
        "Liu, Rong",
    ),
    year=2025,
    title=(
        "A mixture learning strategy for predicting aquifer "
        "permeability coefficient K"
    ),
    journal="Computers & Geosciences",
    volume="196",
    pages="105819",
    doi="10.1016/j.cageo.2024.105819",
)


@register(
    "learning.mxs",
    summary="Predict K from logs when K is known in few layers",
    status="experimental",
    assumptions=(
        "Layers of one group have similar K. Predicted groups count "
        "for the classes of K measured in them, which the paper does "
        "not do."
    ),
    reference=_PAPER,
)
@with_docs(_MXS_DOCS)
class MXS(GroundwaterClassifier):
    """Predict K with the mixture learning strategy (MXS).

    The permeability coefficient K is measured in a few layers only.
    MXS also learns from the other layers. It sorts all the layers in
    naive groups of aquifers (NGA), gives the group as the label of
    each layer without K, and trains one classifier on both kinds of
    labels. A predicted group then counts for the classes of K that
    were measured in that group.

    Parameters
    ----------
    estimator : str or estimator, default="random_forest"
        ``"random_forest"``, ``"svm"``, ``"logistic"``, or any
        scikit-learn classifier.
    n_groups : int or "auto", default=3
        Number of naive groups of aquifers. ``"auto"`` takes the
        number, from 2 to 8, with the best silhouette.
    threshold : float, default=0.5
        Share of one class of K in a group from which the group gets
        the name of this class. It changes ``labels_`` and
        ``predict_labels``, never ``predict``.
    min_agreement : float, default=0.4
        Lowest ``agreement_`` at which the model uses the groups.
        Below it, the model learns from the layers with a known K
        only, and warns. With 0, it always uses the groups, as in the
        paper. The default comes from simulations, not from the paper.
    %(features)s
    %(random_state)s
    %(verbose)s

    Attributes
    ----------
    classes_ : ndarray
        The classes of K.
    labels_ : ndarray of str
        The MXS target: the class where K is known, elsewhere the
        group. ``"K13*"`` is group 3, similar to class K1. ``"2*"`` is
        group 2, similar to no class.
    groups_ : ndarray of int
        Group of each layer. Group 1 is the largest.
    counts_ : DataFrame
        Number of layers with a known K, by class and by group.
    similarity_ : DataFrame
        Share of each class of K in each group. A column is missing
        when K was never measured in the group.
    agreement_ : float
        How well the groups alone find the class of K, from 0 (no
        better than chance) to 1.
    uses_groups_ : bool
        Whether the model learned from the groups.
    %(attributes)s

    See Also
    --------
    permeability_classes : Turn K into classes.
    validate_boreholes : Measure how good the model is in new
        boreholes.

    Notes
    -----
    The strategy helps when the groups follow K. When they do not,
    the groups hide what the known K teach, which is why
    ``min_agreement`` exists. Measure the result with
    ``validate_boreholes``.

    Examples
    --------
    >>> import numpy as np
    >>> import watex as wx
    >>> rng = np.random.default_rng(0)
    >>> rock = np.repeat([0, 1, 2], 50)
    >>> logs = rng.normal(size=(150, 2)) + 6 * np.c_[rock, rock % 2]
    >>> y = np.full(150, None, dtype=object)
    >>> y[[0, 50, 100]] = ["K1", "K2", "K3"]
    >>> model = wx.MXS(random_state=0).fit(logs, y)
    >>> model.predict(logs[[10, 60, 110]]).tolist()
    ['K1', 'K2', 'K3']
    """

    # validate_boreholes gives it the layers without a result too.
    _learns_without_y = True

    def __init__(
        self,
        estimator: Any = "random_forest",
        *,
        n_groups: int | str = 3,
        threshold: float = 0.5,
        min_agreement: float = 0.4,
        features: Any = None,
        random_state: Any = None,
        verbose: int | bool | None = None,
    ) -> None:
        super().__init__(
            estimator,
            features=features,
            random_state=random_state,
            verbose=verbose,
        )
        self.n_groups = n_groups
        self.threshold = threshold
        self.min_agreement = min_agreement

    @with_docs(_MXS_DOCS)
    def fit(self, X: Any, y: ArrayLike) -> MXS:
        """Learn from layers with and without a known K.

        Parameters
        ----------
        %(layers)s
        y : array-like of shape (n_layers,)
            Class of K of each layer, None or NaN where K is unknown.
        """
        if not 0 < self.threshold <= 1:
            raise ValidationError(
                "`threshold` must be above 0 and at most 1, got "
                f"{self.threshold!r}."
            )
        if not 0 <= self.min_agreement <= 1:
            raise ValidationError(
                "`min_agreement` must be from 0 to 1, got "
                f"{self.min_agreement!r}."
            )
        values, known = _check_partial(X, y)
        self.classes_, codes = np.unique(values, return_inverse=True)
        self.fit_log_ = []
        tracker = current_tracker()
        with tracker.stage("features"):
            X, prepare = self._start(X, values, known)
            prepared = prepare.fit_transform(X)

        self.groups_ = self._sort_layers(prepared)
        self._compare_with_k(codes, self.groups_[known])

        # Classes come first, then groups. The model sees numbers
        # without a gap, which some libraries need.
        labels = len(self.classes_) + self.groups_ - 1
        labels[known] = codes
        self.labels_ = self._names()[labels]
        used = known | self.uses_groups_
        self._seen, labels = np.unique(
            labels[used], return_inverse=True
        )
        with tracker.stage("model"):
            model = self._make().fit(prepared[used], labels)
        self.pipeline_ = Pipeline(
            [("prepare", prepare), ("model", model)]
        )
        return self

    def _sort_layers(self, prepared: Any) -> NDArray:
        n = prepared.shape[0]
        # One seed, so that a random generator gives one clustering.
        seed = check_random_state(self.random_state).randint(2**31 - 1)

        def cluster(count: int) -> NDArray:
            return KMeans(
                count, n_init=10, random_state=seed
            ).fit_predict(prepared)

        if isinstance(self.n_groups, str):
            if self.n_groups != "auto":
                raise ValidationError(
                    "`n_groups` must be a number or 'auto', got "
                    f"{self.n_groups!r}."
                )
            counts = [k for k in _AUTO if k < n]
            tried, scores = {}, {}
            with current_tracker().stage(
                "groups", len(counts)
            ) as progress:
                for k in counts:
                    found = tried[k] = cluster(k)
                    if not 1 < len(np.unique(found)) < n:
                        progress.step(groups=k)
                        continue
                    scores[k] = silhouette_score(
                        prepared,
                        found,
                        sample_size=min(n, _AUTO_LAYERS),
                        random_state=seed,
                    )
                    progress.step(
                        groups=k, silhouette=float(scores[k])
                    )
            if not scores:
                raise ValidationError(
                    "The layers are too few or too alike to choose "
                    "`n_groups`. Give a number."
                )
            best = max(scores, key=scores.__getitem__)
            self.fit_log_.append(
                f"{best} groups have the best silhouette "
                f"({scores[best]:.2f})."
            )
            groups = tried[best]
        else:
            if self.n_groups < 1 or self.n_groups % 1:
                raise ValidationError(
                    "`n_groups` must be a whole number from 1, got "
                    f"{self.n_groups!r}."
                )
            groups = cluster(min(int(self.n_groups), n))
        # The numbers of K-Means depend on the seed, the sizes hardly.
        sizes = np.bincount(groups)
        rank = np.argsort(np.argsort(-sizes, kind="stable"))
        return rank[groups] + 1

    def _compare_with_k(self, codes: NDArray, groups: NDArray) -> None:
        shape = len(self.classes_), int(self.groups_.max())
        counts = np.zeros(shape)
        np.add.at(counts, (codes, groups - 1), 1)
        frame = pd.DataFrame(
            counts.astype(int),
            index=pd.Index(self.classes_, name="class"),
            columns=pd.Index(range(1, shape[1] + 1), name="group"),
        )
        self.counts_ = frame
        self.similarity_ = frame / frame.sum().replace(0, np.nan)
        # One layer more in each group, shared like all the known K.
        # So a group with few measured layers is not sure of its
        # class, and a group with none has the usual shares.
        usual = counts.sum(axis=1, keepdims=True) / counts.sum()
        self._shares = (counts + usual) / (counts.sum(axis=0) + 1)

        self.agreement_ = 1.0
        if shape[0] > 1:
            found = counts.argmax(axis=0)[groups - 1]
            score = balanced_accuracy_score(codes, found)
            chance = 1 / shape[0]
            self.agreement_ = max(0.0, (score - chance) / (1 - chance))
        self.uses_groups_ = self.agreement_ >= self.min_agreement
        message = (
            "The groups agree with the known classes at "
            f"{self.agreement_:.0%} (0% is chance)."
        )
        if not self.uses_groups_ and len(groups) < len(self.groups_):
            message += (
                " This is below `min_agreement`, so the model learned "
                "from the known layers only. To use the groups "
                "anyway, set min_agreement=0."
            )
            warnings.warn(message, WatexWarning, stacklevel=5)
        self.fit_log_.append(message)

    def _names(self) -> NDArray:
        """Name the labels, the classes first and then the groups."""
        names = [str(c) for c in self.classes_]
        for group, shares in self.similarity_.items():
            alike = ""
            if shares.max() >= self.threshold:
                alike = str(shares.idxmax())
            names.append(f"{alike}{group}*")
        return np.asarray(names, dtype=object)

    @with_docs(_MXS_DOCS)
    def predict_proba(self, X: Any) -> NDArray:
        """Return the probability of each class of K.

        Parameters
        ----------
        %(layers)s

        Returns
        -------
        ndarray of shape (n_layers, n_classes)
            In the order of ``classes_``.
        """
        X = self._prepare(X)
        meaning = np.vstack(
            [np.eye(len(self.classes_)), self._shares.T]
        )[self._seen]
        if hasattr(self.pipeline_, "predict_proba"):
            return self.pipeline_.predict_proba(X) @ meaning
        return meaning[self.pipeline_.predict(X)]

    @with_docs(_MXS_DOCS)
    def predict(self, X: Any) -> NDArray:
        """Predict the class of K, never a group.

        Parameters
        ----------
        %(layers)s

        Returns
        -------
        ndarray of shape (n_layers,)
        """
        best = self.predict_proba(X).argmax(axis=1)
        return self.classes_[best]

    @with_docs(_MXS_DOCS)
    def predict_risk(self, X: Any) -> NDArray:
        """Return the risk that the predicted class of K is wrong.

        It is 1 minus the probability of the class. It holds only for
        layers like the ones of ``fit``, so check it in boreholes that
        the model does not know.

        Parameters
        ----------
        %(layers)s

        Returns
        -------
        ndarray of shape (n_layers,)
        """
        return 1 - self.predict_proba(X).max(axis=1)

    @with_docs(_MXS_DOCS)
    def predict_labels(self, X: Any) -> NDArray:
        """Predict the MXS labels: classes of K, or groups.

        Parameters
        ----------
        %(layers)s

        Returns
        -------
        ndarray of str of shape (n_layers,)
            Named as in ``labels_``.
        """
        X = self._prepare(X)
        return self._names()[self._seen[self.pipeline_.predict(X)]]


def _check_partial(X: Any, y: ArrayLike) -> tuple[NDArray, NDArray]:
    """Return the known classes, and where they are known."""
    if y is None:
        raise ValidationError(
            "This model requires y to be passed, but the target y is "
            "None."
        )
    y = column_or_1d(y, warn=True)
    check_consistent_length(X, y)
    known = ~pd.isna(y)
    if not known.any():
        raise ValidationError(
            "K is unknown in all the layers. Give at least a few "
            "classes in `y`."
        )
    values = y[known]
    if values.dtype == object:
        # Without the missing values, the classes can have one type.
        values = np.asarray(values.tolist())
    if values.dtype.kind == "f" and np.isinf(values).any():
        raise ValidationError("The target contains infinity.")
    if values.dtype.kind == "f" and (values % 1).any():
        raise ValidationError(
            "Unknown label type: continuous. The target must hold "
            "classes. Turn K into classes with permeability_classes."
        )
    check_classification_targets(values)
    return values, known
