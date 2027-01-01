from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.utils import check_random_state

from ..api.docs import SHARED_DOCS
from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import NOT_NEGATIVE, validate_params
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..mesh import Mesh2D
from ..survey import RefractionSurvey
from ._rays import RaySolver


def make_rays(mesh: Mesh2D, survey: RefractionSurvey) -> RaySolver:
    """Prepare the rays between the shots and the geophones."""
    shots = survey.data[["shot", "shot_depth"]].to_numpy()
    places = survey.data[["geophone"]].to_numpy()
    places = np.column_stack([places, np.zeros(len(places))])
    both, number = np.unique(
        np.vstack([shots, places]), axis=0, return_inverse=True
    )
    return RaySolver(mesh, both, number.reshape(2, -1).T)


@with_docs(SHARED_DOCS)
@validate_params({"noise": NOT_NEGATIVE})
def simulate_arrivals(
    survey: RefractionSurvey,
    mesh: Mesh2D,
    velocity: ArrayLike,
    *,
    noise: float = 0.5,
    random_state: Any = None,
) -> RefractionSurvey:
    """Return the survey with the first arrivals over a known ground.

    Parameters
    ----------
    survey : RefractionSurvey
        The shots and the geophones, from
        :func:`~watex.make_refraction`.
    mesh : Mesh2D
        The cells of the ground.
    velocity : float or array-like of shape (n_cells,)
        Velocity of the wave in each cell (m/s).
    noise : float, default=0.5
        Usual error of a time (ms).
    %(random_state)s

    Returns
    -------
    RefractionSurvey

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.make_refraction(24, spacing=5)
    >>> mesh = wx.Mesh2D.from_stations(plan.stations, depth=30)
    >>> speed = mesh.fill(500)
    >>> speed[mesh.box(depth=(8, 99))] = 3000
    >>> line = wx.simulate_arrivals(plan, mesh, speed, random_state=0)
    >>> bool(line.data["time"].max() < 90)
    True
    """
    speed: NDArray = np.broadcast_to(
        np.asarray(velocity, dtype=float), (mesh.n_cells,)
    )
    if not (speed > 0).all():
        raise ValidationError("The velocity must be more than 0.")
    exact = 1e3 * make_rays(mesh, survey).times(speed)
    rng = check_random_state(random_state)
    time = exact + noise * rng.standard_normal(len(exact))
    # Near the shot, the noise is not larger than the time.
    return survey.with_data(time=np.maximum(time, exact / 2))
