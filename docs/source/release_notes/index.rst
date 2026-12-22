.. _release-notes:

Release notes
=============

Version 2.0, in development
---------------------------

WATex 2.0 is written again from the start, around one pattern: create, ``fit``, read the
results. Nothing is on PyPI yet. The interface can still change before the release.

**New**

- Sections of the ground, with topography: :class:`~watex.ERT`, :class:`~watex.IP`,
  :class:`~watex.SIP` and :class:`~watex.SSIP`, and the simulation of a survey before
  the field.
- :meth:`~watex.ERT.explore`, which finds many sections that explain the same data, and
  gives the interval of a zone or the chance of a value. :class:`~watex.IP` has it too.
- Self-potential: simple sources, and where the water leaves and arrives.
- Pumping tests, step tests and the long-term yield of a borehole.
- :class:`~watex.WaterQuality`, which checks an analysis and compares it with the limits
  for drinking and for irrigation, and suggests treatments.
- Intervals around every prediction, and tests in areas that the model did not see.
- :class:`~watex.GroundwaterExploration`, from known boreholes to ranked sites.
- Five complete :ref:`examples <examples>`, from the data to a decision.
- Pipelines that start from field files, and plug-ins of other packages.
- Rock physics: Archie, Waxman-Smits, Cole-Cole and others.

**Changed since 0.3**

- Soundings are really inverted, with 95 percent intervals.
- The anomaly of a profile goes up to its shoulders instead of three stations on each
  side. ``method="watex1"`` gives the numbers of 0.3 again.
- The ohmic area is measured against the curve of a perfectly resistive basement.
  ``area_method="watex1"`` gives the old values.
- ``MXS`` uses its groups only when they agree with the measured permeabilities.

**Removed**

- The electromagnetic methods. They continue in `pyCSAMT
  <https://github.com/earthai-tech/pycsamt>`__.

A program written for 0.3 does not run with 2.0. Keep ``watex==0.3.3`` in its own
environment until you have moved it.
