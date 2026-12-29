.. _guide-ert:

Electrical resistivity tomography (ERT)
=======================================

A fracture zone is narrow and nearly vertical. A profile sees it at one depth,
and a sounding supposes that it does not exist. Electrical resistivity
tomography (:term:`ERT`) uses many electrodes along a line, combines them in
hundreds of measurements, and gives a section with both the distance and the
depth.

To see what the method can and cannot do, start from a ground that you know. A
layer of 120 ohm.m covers a rock of 600 ohm.m, cut by a zone of 60 ohm.m from
70 to 85 m:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey(
   ...     "dipole_dipole", n_electrodes=32, spacing=5
   ... )
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(600)
   >>> rho[mesh.box(depth=(0, 4))] = 120
   >>> rho[mesh.box(x=(70, 85), depth=(4, 40))] = 60
   >>> ground = wx.Ground2D(mesh, rho)
   >>> line = ground.simulate(plan, noise=0.03, random_state=0)
   >>> line
   ElectricalSurvey(378 measurements, 32 electrodes from 0 to 155 m)

``line`` holds what an instrument would measure, with an error of 3 percent.
From here, a field file works in the same way: replace ``line`` by the path of a
Res2dinv file, a ``.WDA`` file or a table.

.. code-block:: pycon

   >>> ert = wx.ERT().fit(line)
   >>> print(ert.summary())
   Electrical resistivity tomography
     misfit      2.968 %
     abs_error   2.435 %
     n_data      378
     n_doubtful  0
     n_iter      7

.. figure:: /images/user_guide/ert_fracture_zone.png
   :alt: The simulated ground, the measured and calculated pseudosections and the section.
   :align: center
   :width: 95%

   From top to bottom: the ground, the measurements, what the section gives, and
   the section. The measured view is not the ground: the zone is hardly a zone
   there.

The section finds the top layer and the conductive zone, at its place and with
its width. The limits are gradual, because many sections explain the same data
and WATex keeps the smoothest one. Where you expect sharp limits, compare with
``ERT(style="blocky")``. :ref:`guide-ert-settings` compares the options.

Quality of a section
--------------------

Three numbers judge the result. ``misfit_`` should come close to the error of
the measurements, here 3 percent. ``n_doubtful_`` counts the measurements that
do not fit the others, and that count less. ``coverage`` tells, for each block,
how much the data depend on it:

.. code-block:: pycon

   >>> section = ert.section_
   >>> zone = section["x"].between(70, 85)
   >>> for low, high in [(0, 4), (4, 10), (10, 18)]:
   ...     part = section[zone & section["depth"].between(low, high)]
   ...     rho, seen = part[["resistivity", "coverage"]].median()
   ...     print(f"{low}-{high} m: {rho:.0f} ohm.m, coverage {seen:.2f}")
   0-4 m: 135 ohm.m, coverage 0.59
   4-10 m: 80 ohm.m, coverage 0.14
   10-18 m: 80 ohm.m, coverage 0.03

The zone comes out at 80 ohm.m instead of 60, because the smoothing mixes it with
the rock on both sides. The coverage falls fast with the depth. At the bottom of
the figure, the section owes more to the smoothing than to the data.

.. _guide-ert-explore:

Uncertainty of each part
------------------------

The section is only one of those that explain the data. ``explore`` finds many
others, and the parts where they differ are those that the data cannot decide. It
takes about half a minute here. A line with thousands of measurements can take an
hour, so save the figures that you need:

.. code-block:: pycon

   >>> ert = ert.explore(random_state=0)
   >>> print(ert.zone(x=(70, 85), depth=(4, 15)).round(0).to_string())
   low       62.0
   median    77.0
   high      88.0

``zone`` gives the mean resistivity of a target with its :term:`interval <coverage>`:
at least 90 percent of the sections are between ``low`` and ``high``. ``chance`` answers a
question about a limit, such as the resistivity below which you expect a fractured
rock:

.. code-block:: pycon

   >>> chance = ert.chance(below=100)
   >>> section = ert.section_
   >>> zone = section["x"].between(72, 83)
   >>> for low, high in [(4, 10), (18, 26)]:
   ...     part = zone & section["depth"].between(low, high)
   ...     print(f"{low}-{high} m: {chance[part].mean():.0%}")
   4-10 m: 83%
   18-26 m: 35%
   >>> axes = ert.plot(["low", "high"])
   >>> ax = ert.plot_chance(below=100)

.. figure:: /images/user_guide/ert_intervals.png
   :alt: Both ends of the likely resistivities and the chance of less than 100 ohm.m.
   :align: center
   :width: 95%

   The low end, the high end, and the chance that the resistivity is below
   100 ohm.m. The zone is there even at the high end, so it is real. Below 20 m,
   the data no longer decide if it continues.

Look at a structure in both ends. If it is only in one of them, do not drill for it
without other data.

.. warning::

   The sections share one supposition: neighbors are alike. A narrow or sharp
   zone can therefore have a stronger contrast than its interval says. Here the
   true value is 60 ohm.m, below the low end of 62. The interval of one block is
   wider and does hold it.

Choice of the views
-------------------

``plot`` draws the section alone. Ask for one other view, for a list, or for
``"all"``:

.. code-block:: pycon

   >>> ax = ert.plot("misfit")
   >>> axes = ert.plot(["measured", "section"])
   >>> table = ert.section_[["x", "depth", "resistivity"]]
   >>> table.to_csv("section.csv", index=False)  # doctest: +SKIP

Use ``"misfit"`` first on a new line: bad measurements that share one electrode
appear as a diagonal. The table goes to a map or to another program.

On a slope, give the elevations with ``fit(..., topography="elevation.csv")``, a
table with the columns ``x`` and ``elevation``. The calculation then follows the
hill. ``plot(stations={"BH1": 120})`` writes the name of a borehole on the
ground surface. :ref:`guide-ert-field` shows what a forgotten hill does, and how to find a
bad electrode.

.. warning::

   The calculation supposes that the ground does not change across the line. A
   zone that the line crosses at a sharp angle looks wider than it is, and an
   object beside the line can appear under it.

Position of each measurement
----------------------------

A measurement uses four electrodes: the current goes from A to B, and the voltage is read between M and N. The
survey keeps them in a table, with the resistance and its error:

.. code-block:: pycon

   >>> line.to_frame().round(2).head(3)
         a     b     m     n  resistance  error  resistivity
   0   5.0   0.0  10.0  15.0        1.56   0.03       146.58
   1  10.0   5.0  15.0  20.0        1.50   0.03       140.94
   2  15.0  10.0  20.0  25.0        1.52   0.03       143.38
   >>> place = line.pseudo_position()
   >>> print(f"{place['depth'].min():.1f} to {place['depth'].max():.1f} m")
   2.1 to 26.0 m

.. figure:: /images/user_guide/ert_pseudo_position.png
   :alt: The places of 378 measurements under a line of 32 electrodes.
   :align: center
   :width: 95%

   Each point is one measurement, drawn at the depth where half of the signal comes from above in a uniform ground.
   Three of them are shown with their electrodes.

Two things follow from the figure. The points make a triangle, so the two ends of the line are never seen at depth: put the
target in the middle of the line. And the deepest points come from the largest distances, whose voltages are the smallest and
the first to be lost in the noise.

Calculation of the section
--------------------------

The measurements are fewer than the blocks of the section, so many sections explain them. WATex chooses with the sum of two
terms, :eq:`eq-ert-objective`: the difference with the data, and the difference between neighbors. It starts from a uniform ground,
changes it a little, calculates the measurements again, and stops when they agree within their errors.

The first term is easy to check, because the calculated values are kept:

.. code-block:: pycon

   >>> import numpy as np
   >>> measured = line.to_frame()["resistivity"].to_numpy()
   >>> away = 100 * np.abs(np.log(measured / ert.predicted_))
   >>> print(f"half of the measurements: less than {np.median(away):.1f} %")
   half of the measurements: less than 2.1 %
   >>> print(f"the worst one: {away.max():.0f} %")
   the worst one: 9 %
   >>> int((ert.weight_ < 0.5).sum())
   0

.. figure:: /images/user_guide/ert_fit.png
   :alt: Measured against calculated resistivities, and the differences.
   :align: center
   :width: 95%

   Left: each measurement against the value that the section gives. Right: the differences, with a bell curve of 3
   percent. A point that counts less would be orange, and this good line has none.

On a good line, the points follow the diagonal from one end to the other, and the differences look like a bell. A group of points
that leaves the diagonal together often shares one electrode: ``ert.plot("misfit")`` shows where.

Comparison with a borehole
--------------------------

The driller asks for numbers at one place. Take the column of blocks that is nearest to a station:

.. code-block:: pycon

   >>> def column(section, x):
   ...     nearest = (section["x"] - x).abs()
   ...     part = section[nearest == nearest.min()]
   ...     return part.groupby("depth")["resistivity"].median()
   >>> table = ert.section_
   >>> for x in (30, 78):
   ...     rho = column(table, x)
   ...     print(f"at {x} m:", rho[rho.index < 20].round(0).tolist())
   at 30 m: [118.0, 138.0, 218.0, 377.0, 571.0, 699.0, 716.0]
   at 78 m: [145.0, 123.0, 81.0, 54.0, 47.0, 55.0, 73.0]

.. figure:: /images/user_guide/ert_boreholes.png
   :alt: Resistivity against depth in the rock and in the fractured zone.
   :align: center
   :width: 90%

   The section read like a log at two places. The dashed lines are the true ground, and the bands are the intervals
   of ``explore``.

At 30 m, the resistivity climbs slowly from the soil to the rock, although the true limit is sharp. The depth of the limit is near the middle of
this climb. At 78 m it stays low. Below 20 m, the band becomes wide, and the curve goes back towards the mean of the line:
this is not a property of the ground.

Choice of a drilling point
--------------------------

``chance`` turns the section into a decision. The question here: where is the resistivity below 100 ohm.m, between 6 and 16 m?

.. code-block:: pycon

   >>> chance = ert.chance(below=100)
   >>> depth = table["depth"].between(6, 16)
   >>> along = chance[depth].groupby(table["x"][depth]).mean()
   >>> print(along[along > 0.3].round(2).to_string())
   x
   73.75    0.77
   76.25    0.96
   78.75    0.96
   81.25    0.84
   83.75    0.36

.. figure:: /images/user_guide/ert_drilling_point.png
   :alt: The chance of a low resistivity along the line.
   :align: center
   :width: 85%

   The chance of less than 100 ohm.m between 6 and 16 m, along the line. The dashed lines are the true
   limits of the zone.

The best place is between 76 and 79 m, in the middle of the zone, and the chance falls on both sides. Drill in the middle: a borehole at
the edge of a narrow zone leaves it as soon as the zone is not perfectly vertical.

The limit of 100 ohm.m is a choice. Take it from a borehole of the region if you can, because a wet fractured
granite and a wet sand do not have the same resistivity.

Station names and figures for a report
--------------------------------------

``stations`` writes the names of boreholes, of a road or of a village on the surface, and ``levels`` fixes the colors. With the same
levels, two lines can be compared by eye:

.. code-block:: pycon

   >>> levels = [30, 60, 100, 150, 250, 400, 600, 900]
   >>> ax = ert.plot(stations={"BH1": 78, "road": 120}, levels=levels)

.. figure:: /images/user_guide/ert_stations.png
   :alt: The section with two names on the surface and fixed colors.
   :align: center
   :width: 95%

   The same section with fixed colors and two names.

The line of distances stands a little above the section, as in RES2DINV. The option
``ruler_gap`` sets this space in points, on flat ground and over hills. With 0, the line lies
on the ground:

.. code-block:: pycon

   >>> with wx.option_context(ruler_gap=0):
   ...     ax = ert.plot(levels=levels)

``wx.set_options(ruler_gap=10)`` changes it for all the sections that you draw after it: ERT, IP,
SIP, SSIP, self-potential, measured sections and time-lapse.

All the views have a name:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Name
     - What it shows
   * - ``"section"``
     - The resistivity of the ground
   * - ``"measured"``, ``"calculated"``
     - The apparent resistivity, from the field and from the section
   * - ``"misfit"``
     - Their difference, for each measurement
   * - ``"coverage"``
     - How much the data depend on each block
   * - ``"low"``, ``"median"``, ``"high"``
     - The ends and the middle of the likely values, after ``explore``
   * - ``"uncertainty"``
     - The factor between the middle and the ends, after ``explore``
   * - ``"all"``
     - Measured, calculated and section, as in Res2dinv

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 18 18 64

   * - Option
     - Default
     - When to change it
   * - ``style``
     - ``"smooth"``
     - ``"blocky"`` for fresh rock under a weathered layer
   * - ``robust``
     - ``True``
     - ``False`` only for simulated data without bad points
   * - ``error``
     - 0.03
     - 0.05 or more on dry ground, where the contacts are poor
   * - ``flatness``
     - 1.0
     - 3 for layers, 0.3 for dikes and fractures
   * - ``depth``
     - 1.5 times the data
     - A line with a very long distance and few deep points
   * - ``max_iter``
     - 10
     - WATex says that the section still changes

:ref:`guide-ert-settings` shows what they do to one line.

Complete script for your data
-----------------------------

This script reads a file, with its topography if you have it, writes all the views, finds the intervals and gives the best place for a limit
that you choose: ``python study_ert.py my_line.dat --topography hills.csv --below 100``. Without a file, it uses the line of this page.

.. code-dropdown:: /../scripts/study_ert.py
   :language: python
   :title: View the script: study_ert.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   real_boreholes
   ert_field_line
   ert_water
   ert_electrodes_in_boreholes
   ert_electrodes_beside
   ert_long_lines
   ert_real_hills
   ert_settings
   ert_strong_rock
   ert_res2dinv
   ert_dots
   ert_blocks
   ert_rock_depth
   ert_lines

.. code-dropdown:: /../scripts/generate_user_guide_ert.py
   :language: python
   :title: View the script of the figures on this page
