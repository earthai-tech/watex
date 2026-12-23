from __future__ import annotations

import numpy as np

from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import COUNT, validate_params, whole_from
from ..exceptions import SurveyError, ValidationError
from ..survey import Shot

# Places of the feedback that give the longest sequence.
_TAPS = {
    2: (2, 1),
    3: (3, 2),
    4: (4, 3),
    5: (5, 3),
    6: (6, 5),
    7: (7, 6),
    8: (8, 6, 5, 4),
    9: (9, 5),
    10: (10, 7),
}


@validate_params(
    {
        "order": [whole_from(2, 10)],
        "samples_per_step": COUNT,
    }
)
def pseudorandom_signal(
    order: int = 5, *, samples_per_step: int = 1
) -> NDArray[np.float64]:
    """Return one period of a pseudorandom signal of +1 and -1.

    Its energy is spread almost equally over many frequencies, so one
    injection measures them all. The signal repeats itself after
    ``2**order - 1`` steps.

    Parameters
    ----------
    order : int, default=5
        From 2 to 10.
    samples_per_step : int, default=1
        How many times each step is repeated.

    Returns
    -------
    ndarray of shape ((2**order - 1) * samples_per_step,)

    Examples
    --------
    >>> from watex.processing import pseudorandom_signal
    >>> pseudorandom_signal(3).astype(int).tolist()
    [1, 1, 1, -1, -1, 1, -1]
    """
    if order not in _TAPS:
        raise ValidationError(
            f"`order` must be from 2 to 10, got {order!r}."
        )
    if samples_per_step < 1:
        raise ValidationError("`samples_per_step` must be 1 or more.")
    state, out = [1] * order, []
    for _ in range(2**order - 1):
        out.append(state[-1])
        new = 0
        for tap in _TAPS[order]:
            new ^= state[tap - 1]
        state = [new, *state[:-1]]
    return np.repeat(2.0 * np.array(out) - 1, samples_per_step)


def shot_from_signals(
    current: ArrayLike,
    voltage: ArrayLike,
    *,
    sampling_rate: float,
    base_frequency: float,
    n_frequencies: int = 16,
    m: ArrayLike,
    n: ArrayLike,
    a: float,
    b: float = np.inf,
    name: str = "shot",
) -> Shot:
    """Compute the spectra of recorded signals.

    Each period of the signal is one repeat. A slow drift of the
    electrodes is removed from each repeat at the same time.

    Parameters
    ----------
    current : array-like of shape (n_samples,)
        Current (A).
    voltage : array-like of shape (n_channels, n_samples)
        Voltage of each channel (V), at the same times.
    sampling_rate : float
        Samples per second.
    base_frequency : float
        Frequency at which the signal repeats itself (Hz).
    n_frequencies : int, default=16
        How many multiples of the base frequency to use.
    m, n : array-like of shape (n_channels,)
        Positions of the potential electrodes (m).
    a, b : float
        Positions of the current electrodes (m). ``b`` is infinitely
        far by default.
    name : str, default="shot"
        Name of the shot.

    Returns
    -------
    Shot
    """
    size = sampling_rate / base_frequency
    period = round(size)
    if abs(size - period) > 1e-6 * size or (
        period < 2 * n_frequencies + 3
    ):
        raise ValidationError(
            "One period must be a whole number of samples, and at "
            f"least {2 * n_frequencies + 3} of them. Here it is "
            f"{size:g}."
        )
    signals = np.vstack(
        [np.atleast_2d(current), np.atleast_2d(voltage)]
    ).astype(float)
    repeats = signals.shape[1] // period
    if repeats < 1:
        raise SurveyError("The signals are shorter than one period.")
    signals = signals[:, : repeats * period]
    parts = signals.reshape(len(signals), repeats, period)
    time = np.arange(period) / period
    turns = 2 * np.pi * np.outer(time, np.arange(1, n_frequencies + 1))
    base = np.column_stack(
        [np.ones(period), time, np.cos(turns), np.sin(turns)]
    )
    found = parts @ np.linalg.pinv(base).T
    real = found[..., 2 : 2 + n_frequencies]
    spectra = real - 1j * found[..., 2 + n_frequencies :]
    return Shot(
        name=name,
        a=float(a),
        b=float(b),
        m=np.atleast_1d(np.asarray(m, dtype=float)),
        n=np.atleast_1d(np.asarray(n, dtype=float)),
        frequency=base_frequency * np.arange(1, n_frequencies + 1),
        current=spectra[0],
        voltage=spectra[1:],
    )
