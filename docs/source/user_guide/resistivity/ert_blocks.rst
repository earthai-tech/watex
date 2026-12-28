.. _guide-ert-blocks:

ERT: Blocks and known zones
===========================

The options of :class:`~watex.ERT` choose the kind of section. :class:`~watex.SectionSettings` goes further: the
size of the blocks, the rows under a hill, the parts of the ground that you know, and the limits of the
resistivity. :class:`~watex.IP`, :class:`~watex.SIP` and :class:`~watex.SSIP` take the same settings.

In SBC, a window does the same work with the mouse: see :ref:`app-line-settings`.

Blocks before the inversion
---------------------------

A pocket of clay of 40 ohm.m lies between 4 and 15 m, in a rock of 700 ohm.m:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(700)
   >>> rho[mesh.box(x=(95, 120), depth=(4, 15))] = 40
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)

:meth:`~watex.ERT.plot_blocks` draws the blocks of a survey, without any calculation:

.. code-block:: pycon

   >>> ax = wx.ERT(settings={"block_width": 1}).plot_blocks(line)

``settings`` takes a dictionary, a :class:`~watex.SectionSettings` or the name of a file. The settings of the blocks are:

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Setting
     - Default
     - Meaning
   * - ``block_width``
     - 0.5
     - Width, as a part of the electrode spacing
   * - ``first_row``
     - 0.25
     - Thickness of the first row, as a part of the electrode spacing
   * - ``row_growth``
     - 1.18
     - Each row is this many times thicker than the one above
   * - ``rows``
     -
     - Depths of the limits (m), in place of the two before
   * - ``cells``
     - 4
     - Cells of the calculation between two electrodes

For a first look at a long line, ``{"block_width": 1, "cells": 2}`` is two to three times faster. It is also less exact on
strong contrasts, so keep the defaults for the final section.

Known zones
-----------

The current stays in the clay, so the section draws it deeper than it is:

.. code-block:: pycon

   >>> def under_the_clay(ert):
   ...     table = ert.section_
   ...     part = table["x"].between(100, 115)
   ...     part &= table["depth"].between(16, 24)
   ...     return round(table[part]["resistivity"].median(), -1)
   >>> alone = wx.ERT().fit(line)
   >>> print(f"{under_the_clay(alone):.0f} ohm.m")
   210 ohm.m

The rock has 700 ohm.m there. If a borehole found it at 15 m, say so with a :class:`~watex.KnownZone`:

.. code-block:: pycon

   >>> rock = wx.KnownZone(700, x=(100, 115), depth=(15, 25))
   >>> guided = wx.ERT(settings={"zones": [rock]}).fit(line)
   >>> print(f"{under_the_clay(guided):.0f} ohm.m")
   630 ohm.m
   >>> print(f"{alone.misfit_:.1f} and {guided.misfit_:.1f} %")
   3.1 and 3.1 %

.. figure:: /images/user_guide/ert_known_zone.png
   :alt: The blocks with the known zone, then the section without and with it.
   :align: center
   :width: 95%

   The blocks with the known zone, the section without it, and the section with it. The dashed line is the true clay.

The two sections explain the data equally well. The measurements cannot choose, but the borehole can.

``error`` says how well you know the value: 0.1 by default, for 10 percent. ``sharp=True`` lets the ground change at the
limits of the zone. For another shape than a rectangle, give its ``corners``.

.. important::

   Give only what was measured or seen, and write it in the report. A supposed zone comes back in the section, as
   if the data had found it.

Borders
-------

``borders`` are lines where the ground can change suddenly, such as a fault. Each one is a list of points,
with their distance and depth. The inversion does not smooth across them:

.. code-block:: pycon

   >>> settings = wx.SectionSettings(borders=[[(90, 15), (125, 15)]])
   >>> ert = wx.ERT(settings=settings).fit(line)
   >>> print(f"{under_the_clay(ert):.0f} ohm.m")
   580 ohm.m

Limits, smoothing and hills
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Setting
     - Meaning
   * - ``bounds``
     - Lowest and highest resistivity (ohm.m), such as ``(10, 5000)``
   * - ``start``
     - Resistivity of the first section. A zone that changes with it is not known
   * - ``smoothing``
     - More than 1 for a simpler section, less than 1 for more details
   * - ``deep_smoothing``
     - Each row is smoothed this many times more than the one above
   * - ``enough``
     - Stop at this RMS (%)
   * - ``terrain``
     - How the deep rows go under a hill: ``"follow"`` the ground surface, ``"flatten"`` with depth, or keep the general
       ``"slope"``

The calculation follows the true ground surface with each ``terrain``. On our simulated hills, the three choices gave
almost the same section.

Check of the inversion
----------------------

:meth:`~watex.ERT.plot_errors` shows how far the measurements are, and :meth:`~watex.ERT.plot_progress` the RMS after each
iteration. ``plot("step_2")`` draws the section after the second one:

.. code-block:: pycon

   >>> ax = guided.plot_errors(limit=10)
   >>> ax = guided.plot_progress()
   >>> ax = guided.plot("step_2")
   >>> len(guided.steps_) == guided.n_iter_
   True

``differences_`` has the difference of each measurement in percent, in the order of ``survey_``.

Look of the sections
--------------------

Six options of :func:`~watex.set_options` change all the sections:

.. code-block:: pycon

   >>> look = {"section_fill": "blocks", "section_dots": True}
   >>> with wx.option_context(**look):
   ...     ax = guided.plot("section")

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Effect
   * - ``section_fill="blocks"``
     - The blocks with their exact values, in place of smooth colors
   * - ``section_dots=True``
     - A small white point in each block. Other points are :ref:`below <guide-ert-dots>`
   * - ``section_whole=True``
     - All the blocks, with the sides that have no measurement
   * - ``section_veil=True``
     - Pale colors where the measurements hardly see the ground
   * - ``section_distance="both"``
     - With a topography, the distances are on the ground only (``"top"``). This adds an axis of distances under the section too
   * - ``section_ticks=True``
     - Small ticks without values between the elevations, and a thicker axis
   * - ``section_boreholes=False``
     - Hides the boreholes of a section :ref:`refined with them <guide-ert-rock-depth>`

.. figure:: /images/user_guide/ert_axes.png
   :alt: The same section twice. In the second one, the distances are only on the hills, and the elevations have small ticks.
   :align: center
   :width: 95%

   With ``section_distance="both"``, then the usual axes, with small ticks each metre between the elevations.

.. _guide-ert-dots:

Points on a section
-------------------

``section_dots`` puts rows of small points on the section, to help you read it. There are none by default. Choose them by
your question:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Value
     - Points
     - What they tell you
   * - ``"elevation"``
     - Straight across the section, at round elevations
     - Whether a layer is horizontal or inclined, and where the same elevation is on the other side
   * - ``"depth"``
     - At round depths under the ground surface, with their number
     - How deep to drill at each place
   * - ``"measured"``
     - One for each measurement, at its pseudo-depth
     - Where you have data. Be careful with a part without points
   * - ``"res2dinv"``
     - One between two electrodes, in rows that become straight with depth
     - The same reading as on a section of RES2DINV
   * - ``"blocks"`` or ``True``
     - The center of each block
     - How WATex cut the ground

.. code-block:: pycon

   >>> with wx.option_context(section_dots="elevation"):
   ...     ax = guided.plot("section")

.. figure:: /images/user_guide/ert_dots.png
   :alt: The same section with points at fixed elevations, at fixed depths and at the measurements.
   :align: center
   :width: 95%

   The same section with rows of elevation, rows of depth, and the measurements.

With ``"elevation"`` and ``"depth"``, there is a point under each electrode, so you read the distance too. ``step`` is the
space between two rows, in metres. On a flat ground, both give the depths. A pseudo-depth is only an approximate place, because each
measurement sees a large volume of ground.

.. note::

   The deep rows of RES2DINV are straight, but not at one elevation. On five published sections with hills, they follow the
   general slope of the line, so the same row is several metres higher at one end. To compare elevations, use
   ``"elevation"``.

A dictionary changes the points. Its keys are ``style``, ``step``, ``marker``, ``size``, ``color``, ``edge``,
``edge_width`` and ``alpha``:

.. code-block:: pycon

   >>> own = {"style": "depth", "step": 5, "color": "black"}
   >>> with wx.option_context(section_dots=own):
   ...     ax = guided.plot("section")

``wx.set_options(section_dots="elevation")`` keeps your choice for all the sections of the session.

The same settings on other lines
--------------------------------

A file keeps the settings. SBC reads and writes the same one:

.. code-block:: pycon

   >>> settings.save("fault.json")  # doctest: +SKIP
   >>> ert = wx.ERT(settings="fault.json").fit(line)  # doctest: +SKIP

.. code-dropdown:: /../scripts/generate_user_guide_ert_blocks.py
   :language: python
   :title: View the script of the figures on this page
