.. _tutorial-gravel-model:

Block of the ground and volume of the gravel
============================================

Read the lines
--------------

Each line needs its file and its place. The table of the electrodes gives the place, and also the elevation of the ground:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> places = pd.read_csv("electrodes.csv")
   >>> lines = {
   ...     name: (wx.read_ert(f"{name}.csv"), path)
   ...     for name, path in places.groupby("line")
   ... }
   >>> len(lines), sum(len(survey) for survey, path in lines.values())
   (13, 12246)

Invert them together
--------------------

The gravel has clear limits, so choose ``style="blocky"``. This takes one to three minutes:

.. code-block:: pycon

   >>> model = wx.ERT3D(style="blocky").fit(lines, topography=places)
   >>> round(model.misfit_, 1), model.n_data_, model.n_iter_
   (2.7, 12246, 5)
   >>> model.block_
   GroundBlock(26500 cells of 5 x 5 x 1.73 m, 13 lines, 0 soundings)

Look at each line before the figure. A line at a wrong place, or with bad contacts, has more doubtful measurements than the others:

.. code-block:: pycon

   >>> model.lines_.loc["L03":"L07"].round(1)
         n_data  misfit  doubtful
   line                          
   L03      942     2.6       2.8
   L04      942     2.6       2.9
   L05      942     3.4      10.7
   L06      942     2.5       1.9
   L07      942     2.5       1.3

``L05`` had an electrode with a bad contact. Its wrong values count less, and the lines beside it say what is there.

Draw the block
--------------

.. code-block:: pycon

   >>> levels = [40, 60, 90, 130, 190, 280, 400, 580, 850]
   >>> ax = model.plot(levels=levels)
   >>> ax = model.plot(levels=levels, view=(24, 125))

.. figure:: /images/tutorials/gravel/behind.png
   :alt: The same block from the other side, with another corner open.
   :align: center
   :width: 90%

   The second drawing, from the north-west. The corner in front of the eye is always the open one.

``view`` has the height of the eye and its direction, in degrees. Without ``levels``, WATex chooses the limits between the colors.

.. warning::

   At the short ends of the block, the deep colors only continue those of the middle. The lines see almost nothing there: the deep measurements are in the middle of a line.
   Begin the lines before the zone that you study, and end them after it.

To turn the block with other programs, write it for ParaView: ``model.block_.save("gravel.vtk")``. :class:`~watex.View3D` accepts ``model.block_`` too, and makes a web page with its sections.

Volume of the gravel
--------------------

The clay is under 200 ohm.m and the gravel over 850. The limit between them is not known before, so the tops of the four boreholes choose it:

.. code-block:: pycon

   >>> holes = pd.read_csv("boreholes.csv")
   >>> rule = wx.TargetBodies(
   ...     resistivity=(400, None), density=1.9, min_volume=5000
   ... )
   >>> gravel = rule.fit(model.block_, boreholes=holes)
   >>> gravel.boreholes_[["name", "top", "found"]].round(1)
     name  top  found
   0   B1  3.4    3.3
   1   B2  4.1    3.8
   2   B3  3.1    3.4
   3   B4  2.4    2.6
   >>> body = gravel.bodies_.loc[1]
   >>> body[["volume_low", "volume", "volume_high"]].round(-3).tolist()
   [278000.0, 414000.0, 429000.0]

.. figure:: /images/tutorials/gravel/gravel.png
   :alt: The gravel as one body, thicker along an old river.
   :align: center
   :width: 85%

   The gravel alone. It is thicker along an old river, near the middle of the site.

The top is right within half a metre. The base is another question, because the ground changes slowly there: gravel, then silt, then rock. Compare it with the boreholes too:

.. code-block:: pycon

   >>> limit = gravel.limits_["resistivity"][0]
   >>> def find_base(hole):
   ...     under = model.block_.at(hole.easting, hole.northing)
   ...     return under["depth"][under["resistivity"] > limit].max()
   >>> holes["found"] = [find_base(hole) for hole in holes.itertuples()]
   >>> holes[["name", "base", "found"]].round(1)
     name  base  found
   0   B1   8.1   13.0
   1   B2  14.1   18.2
   2   B3  13.5   16.4
   3   B4  11.4   16.4
   >>> thick = (holes["base"] - holes["top"]).sum()
   >>> ratio = thick / (holes["found"] - holes["top"]).sum()
   >>> float(round(ratio, 2)), float(round(ratio * gravel.volume_, -3))
   (0.67, 277000.0)

The block puts the base too deep at every borehole. Corrected by this ratio, the volume is 8 percent below the true one, which is about 300,000 m³. Without a borehole through the whole gravel, the
reserve would be 38 percent too large. **An inversion in 3D gives the shape. The boreholes give the scale.**
