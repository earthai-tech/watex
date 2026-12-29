from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

from ...api.docs import SHARED_DOCS
from ...api.registry import Reference, register
from ...api.typing import NDArray, PathLike, SurveyLike
from ...compat.sklearn import YES_NO, whole_from
from ...decorators import with_docs
from ...exceptions import ValidationError
from ...io import read_srs
from ...processing import SpreadSpectrumProcessor
from ...survey import SpreadSpectrumSurvey
from ..sip import SIP

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ..ert._settings import SettingsLike


@register(
    "ssip.inversion",
    summary="Sections from spread-spectrum recordings",
    status="experimental",
    assumptions=(
        "The polarization changes slowly over the band, and the "
        "coupling between the cables follows a uniform ground."
    ),
    reference=Reference(
        authors=(
            "Liu, Weiqiang",
            "Chen, Rujun",
            "Cai, Hongzhu",
            "Luo, Weibin",
            "Revil, André",
        ),
        year=2017,
        title=(
            "Correlation analysis for spread-spectrum "
            "induced-polarization signal processing in "
            "electromagnetically noisy environments"
        ),
        journal="Geophysics",
        volume="82",
        pages="E243-E256",
        doi="10.1190/geo2016-0109.1",
    ),
)
@with_docs(SHARED_DOCS)
class SSIP(SIP):
    """Find the sections from spread-spectrum recordings.

    One pseudorandom current measures many frequencies at once. This
    class finds the resistance and the phase of each measurement with
    :class:`~watex.processing.SpreadSpectrumProcessor`, removes the
    coupling between the cables, then finds the sections as
    :class:`~watex.SIP` does. The errors come from the repeats of the
    signal.

    Parameters
    ----------
    style : {"smooth", "blocky"}, default="smooth"
        ``"smooth"`` for gradual changes. ``"blocky"`` for sharp
        limits.
    robust : bool, default=True
        Give less weight to measurements that do not fit the others.
    error : float, default=0.03
        Usual error of the resistivity, as a part of its value.
    phase_error : float, default=1.0
        Smallest error of a phase (mrad). The error found from the
        repeats is added to it.
    flatness : float, default=1.0
        More than 1 for horizontal layers, less than 1 for vertical
        structures.
    depth : float, optional
        Depth of the section (m). By default, 1.5 times the deepest
        measurement.
    max_iter : int, default=10
        Largest number of iterations.
    settings : SectionSettings, dict or path-like, optional
        Finer settings: the blocks, the hills, known zones, a fast
        inversion. See :class:`~watex.SectionSettings`.
    %(solver)s
    n_bands : int, default=4
        The frequencies are averaged in this many groups.
    remove_coupling : bool, default=True
        Remove the coupling between the cables from the phases.
    %(verbose)s

    Attributes
    ----------
    processor_ : SpreadSpectrumProcessor
        The phases before the inversion, in ``processor_.table_``.
    coupling_ : float
        Usual size of the coupling (mrad for each hertz).
    section_, phases_, frequency_, spectral_survey_, phase_misfit_
        And the others, as in :class:`~watex.SIP`.

    Examples
    --------
    >>> import watex as wx
    >>> ssip = wx.SSIP().fit("L22/*.SRS")  # doctest: +SKIP
    >>> ssip.plot(["section", "phase"])  # doctest: +SKIP
    >>> ssip.plot_signal(a=540, m=860)  # doctest: +SKIP
    """

    _kind = "Spread-spectrum induced polarization"
    _reader = staticmethod(read_srs)
    _results = {**SIP._results, "coupling": "mrad/Hz"}

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        **SIP._parameter_constraints,
        "n_bands": [whole_from(2)],
        "remove_coupling": YES_NO,
    }

    def __init__(
        self,
        *,
        style: str = "smooth",
        robust: bool = True,
        error: float = 0.03,
        phase_error: float = 1.0,
        flatness: float = 1.0,
        depth: float | None = None,
        max_iter: int = 10,
        settings: SettingsLike = None,
        solver: str = "watex",
        n_bands: int = 4,
        remove_coupling: bool = True,
        verbose: int | bool | None = None,
    ) -> None:
        super().__init__(
            style=style,
            robust=robust,
            error=error,
            phase_error=phase_error,
            flatness=flatness,
            depth=depth,
            max_iter=max_iter,
            settings=settings,
            solver=solver,
            verbose=verbose,
        )
        self.n_bands = n_bands
        self.remove_coupling = remove_coupling

    def _source(self) -> Any:
        raise ValidationError(
            "SSIP does not keep the recordings. Give them again: "
            "refine(..., data=recordings). trim() can not do it: "
            "take them out with SpreadSpectrumProcessor."
        )

    def fit(
        self,
        data: PathLike | Sequence[PathLike] | SpreadSpectrumSurvey,
        *,
        topography: SurveyLike | None = None,
        b: float | None = None,
    ) -> SSIP:
        """Process the recordings and find the sections.

        Parameters
        ----------
        data : SpreadSpectrumSurvey, str, path-like or list
            The survey, or what :func:`~watex.read_srs` reads, such
            as ``"L22/*.SRS"``.
        topography : str, path-like or DataFrame, optional
            A table with ``x`` and ``elevation`` (m).
        b : float, optional
            Position of the second current electrode (m). By default
            it is taken as infinitely far.

        Returns
        -------
        SSIP
            The fitted object.
        """
        if not isinstance(data, SpreadSpectrumSurvey):
            data = read_srs(data, b=b, topography=topography)
        elif topography is not None or b is not None:
            raise ValidationError(
                "This survey has its own topography and electrodes. "
                "Give them to read_srs instead."
            )
        processor = SpreadSpectrumProcessor(
            n_bands=self.n_bands,
            remove_coupling=self.remove_coupling,
        ).fit(data)
        self.processor_ = processor
        self.coupling_ = processor.coupling_
        super().fit(processor.spectral_survey_)
        return self

    def _compare_with_amplitude(
        self, middle: NDArray, log: list[str]
    ) -> None:
        # The processor already uses the amplitude to find the phase,
        # so comparing them again would prove nothing.
        if self.remove_coupling:
            log.append(
                "The coupling between the cables was removed, usually "
                f"{self.coupling_:.1f} mrad for each hertz. The rest "
                "changes slowly with the frequency by construction, "
                "so do not look for a relaxation time in it."
            )
        else:
            super()._compare_with_amplitude(middle, log)

    @with_docs(SHARED_DOCS)
    def plot_signal(
        self, a: float, m: float, ax: Axes | None = None
    ) -> Axes:
        """Draw the phase of one measurement at every frequency.

        Parameters
        ----------
        a, m : float
            Positions of the current electrode and of the first
            potential electrode (m). The nearest ones are drawn.
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        self._check_fitted()
        return self.processor_.plot(a, m, ax)
