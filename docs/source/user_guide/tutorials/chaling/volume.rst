.. _tutorial-chaling-volume:

The landfill in 3D
==================

The twenty lines were inverted one by one, as if the ground did not change beside them. Here it does change: a leak is a body, not a wall. The lines are 4 to 12 m apart and cross each other,
which is close enough to look for one ground under all of them with :class:`~watex.ERT3D`.

Choice of the lines
-------------------

The 2000 and 3000 lines agree where they cross, and the 1000 lines do not (:doc:`all_lines`). So the volume uses the first twelve. The noisy lines have isolated wrong values, which
:class:`~watex.DataProcessor` takes out first:

.. code-block:: python

   import pandas as pd
   import watex as wx

   positions = pd.read_csv("positions.csv", index_col="line")
   lines = {}
   for name, row in positions.iterrows():
       if name.startswith("G1"):
           continue
       start = row[["start_easting", "start_northing"]].to_numpy(float)
       end = row[["end_easting", "end_northing"]].to_numpy(float)
       # The map shows 300 m, and the last electrode is at 295 m.
       end = start + 295 / 300 * (end - start)
       clean = wx.DataProcessor(steps=["negative", "line_spikes"])
       clean.fit(wx.read_ert(row["file"]))
       lines[name] = clean.data_, [start, end]

   hills = pd.read_csv("elevation.csv")
   model = wx.ERT3D(error=0.05).fit(lines, topography=hills)

``elevation.csv`` has the columns ``easting``, ``northing`` and ``elevation``. The survey measured no elevation, so they come from the Copernicus model of the Earth, one point every 30 m. The lines start and end 10 to
25 m higher than the valley that they cross.

This takes 25 minutes and 12 GB of memory, because the lines go in two directions. One family alone takes less than a minute.

One ground for twelve lines
---------------------------

6,668 measurements in two directions are explained by the same ground, with a misfit of 8 percent. The 3000 lines are the best, at 5 to 7 percent, except G3040: the model does not explain 13 percent of its measurements.
The check of the files had already found that this line is worse than its neighbors.

All of it fits in one figure, with the ground on top and the sections at their places:

.. code-block:: python

   view = wx.View3D(model.block_, topography=hills)
   view.plot("site")
   view.save("landfill.html", "site")

.. figure:: /images/tutorials/chaling/volume_site.png
   :alt: Ground surface with contours, twelve sections in two directions under it, and the volume with an open corner.
   :align: center
   :width: 95%

   The valley, the twelve sections and the volume. Blue is the wet waste, yellow and red the rock. The volume stops 20 m from the lines, because nothing was measured there. Elevations: Copernicus DEM GLO-30.

.. figure:: /images/tutorials/chaling/volume_maps.png
   :alt: Maps of the resistivity at five depths, in the shape of a cross.
   :align: center
   :width: 80%

   The same ground at five depths. The maps stop 20 m from the lines.

Test with a hidden line
-----------------------

Can the volume tell what a line would measure? Give one line a very large error, so that the inversion does not follow it, and compare its measurements with those calculated:

.. code-block:: python

   import numpy as np

   survey, path = lines["G3010"]
   hidden = survey.with_data(error=np.full(len(survey), 1e4))
   family = {n: line for n, line in lines.items() if n.startswith("G3")}
   test = wx.ERT3D(error=0.05).fit(
       family | {"G3010": (hidden, path)}, topography=hills
   )
   one = test.data_.query("line == 'G3010'")
   gap = np.log(one["calculated"] / one["measured"]).abs()

The usual difference is 10 percent for G3010, and 14 percent for the noisier G2020 with the 2000 lines. In the first 3 m it is about 35 percent, because the waste changes in a few metres. Below 16 m it is 6 to 11
percent. So one line out of two is enough here for the deep ground, and not for the shallow waste.

Leak in 3D
----------

.. figure:: /images/tutorials/chaling/volume_section.png
   :alt: Section of G2010 from the volume, over the section inverted alone in 2D.
   :align: center
   :width: 100%

   Line G2010, taken out of the volume and inverted alone. The frame is the excavated part and the star is the tear, both read on Figure 10 of the paper. The white line is 10 ohm.m.

- **The conductive body is the same**, between about 155 and 190 m. The six neighbor lines explain it too, and not G2010 only.
- **The tear is at its edge** in both sections, at 149 m.
- **The bottom is different.** Alone, the line shows a body that goes down to the end of the section. In the volume it stops near 25 m. The tests of :doc:`certainty` had said the same: the data need it down to about 25 m, and not deeper.
- **The rock is less resistive in the volume.** A volume has more unknowns than a section, so it stays smoother. Do not read the resistivity of the rock on it.

The volume does not change the proposal: G2010 is still the first line to open.

.. tip::

   Before a survey, choose parallel lines at most 4 electrode spacings apart. Two directions cost twice as much, but the crossings tell which lines can be believed.

Limits
------

- The elevations are approximate: one point every 30 m, from satellites between 2011 and 2015, before the last waste. A level or a GPS on the lines is better.
- The places come from the map of the report, within a few metres.
- One tear was opened. It confirms the place of the body, and not its bottom.

.. rubric:: Source of the elevations

Copernicus DEM GLO-30, © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved.
