.. _example-hills:

Fracture under the hills
========================

A village wants a borehole, and everyone points to the lowest place, where the ground stays wet. The land around it goes up and down by nearly 30 m,
and one cable is too short to cross it. This study joins three parts of a long line, counts the hills, and compares the lowest place with the others.

The ground is simulated, so the right answer is known. Under 8 m of soil at 150 ohm.m there is a granite of 1500 ohm.m. The lowest place, between 125 and 175 m,
is filled with 16 m of clay. A fractured zone, from 300 to 325 m, goes down through the granite:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> part = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
   >>> hills = pd.DataFrame(
   ...     {
   ...         "x": [0, 60, 110, 150, 210, 260, 300, 350, 395],
   ...         "elevation": [312, 318, 304, 300, 322, 328, 309, 304, 316],
   ...     }
   ... )
   >>> line = wx.join_surveys([part, part, part], starts=[0, 120, 240])
   >>> line = line.with_topography(hills)
   >>> line
   ElectricalSurvey(1134 measurements, 80 electrodes from 0 to 395 m)

Each part has 32 electrodes and covers 35 m of the next one. With real files, give their names to :func:`~watex.join_surveys` in the same way. The measurements
over this ground, with 3 percent of noise, give one section:

.. code-block:: pycon

   >>> mesh = wx.Mesh2D.from_survey(line)
   >>> rho = mesh.fill(1500)
   >>> rho[mesh.box(depth=(0, 8))] = 150
   >>> rho[mesh.box(x=(125, 175), depth=(0, 16))] = 60
   >>> rho[mesh.box(x=(300, 325), depth=(8, np.inf))] = 120
   >>> measured = wx.Ground2D(mesh, rho).simulate(line, random_state=0)
   >>> ert = wx.ERT(style="sharp", error="auto").fit(measured)

.. figure:: /images/examples/hills_section.png
   :alt: Section over two hills. The lowest point is dark blue but red below, and a conductive band goes down at 312 m.
   :align: center
   :width: 100%

   The section of the three parts together. The black lines are the two places to compare.

Two low places
--------------

The lowest point is the most conductive one, so a map of the surface would choose it. Look at three depths, at this place, on the hill and at 312 m:

.. code-block:: pycon

   >>> section = ert.section_
   >>> def under(x, depth):
   ...     near = section["x"].between(x - 8, x + 8)
   ...     part = section[near & section["depth"].between(*depth)]
   ...     return round(float(part["resistivity"].median()), -1)
   >>> places = {150: "lowest point", 230: "hill", 312: "312 m"}
   >>> for depth in [(3, 7), (9, 15), (18, 26)]:
   ...     print(depth, {name: under(x, depth) for x, name in places.items()})
   (3, 7) {'lowest point': 60.0, 'hill': 160.0, '312 m': 140.0}
   (9, 15) {'lowest point': 60.0, 'hill': 1100.0, '312 m': 130.0}
   (18, 26) {'lowest point': 840.0, 'hill': 1360.0, '312 m': 130.0}

.. figure:: /images/examples/hills_depths.png
   :alt: Resistivity with depth at the lowest point, on the hill and at 312 m.
   :align: center
   :width: 80%

   The resistivity with depth. At the lowest point it rises below 13 m, and at 312 m it stays low down to the end of the section.

At the lowest point, the ground becomes a hard rock below about 15 m. The low values were only clay, which holds water and gives very little. At 312 m, the soil looks as anywhere else, but the
rock below keeps 130 ohm.m, ten times less than under the hill. A granite is so conductive only where it is broken or weathered.

Place of the borehole
---------------------

The deep part of the section gives the limits of the zone:

.. code-block:: pycon

   >>> deep = section[section["depth"].between(18, 26)]
   >>> along = deep.groupby("x")["resistivity"].median()
   >>> low = along[along < 300]
   >>> print(f"from {low.index.min():.0f} to {low.index.max():.0f} m")
   from 299 to 324 m

.. figure:: /images/examples/hills_deep.png
   :alt: Resistivity along the line at two depths. The shallow curve is low at 150 m, the deep one at 312 m.
   :align: center
   :width: 90%

   The shallow ground is low at 150 m, and the deep ground at 312 m. The grey band is the simulated fracture.

The simulated zone goes from 300 to 325 m. This place is on a slope, 8 m higher than the lowest point, so nobody would have chosen it from the surface.

Decision
--------

1. Drill at 312 m, in the middle of the zone, and not at the lowest point.
2. Plan at least 40 m. The section ends 26 m under the ground, so what is deeper is not known.
3. Give the driller the elevation too: this place is at about 308 m, and the water level is compared with the other wells by its elevation, not by its depth.
4. If you have one more day, measure a second line 50 m away. A fracture that shows on both gives its direction.

.. warning::

   A clay-filled fault looks like this too, and gives little water. The line shows where the rock changes, and only the borehole shows the flow. Never forget the elevations either: without them, the
   section is wrong and its misfit can stay good, as on the real line of :ref:`guide-ert-real-hills`.

:ref:`guide-ert-long-lines` explains how to join the parts, and :ref:`example-water-or-clay` how the polarization helps to tell clay from water.

.. code-dropdown:: /../scripts/generate_example_water_under_the_hills.py
   :language: python
   :title: View the script of the figures on this page
