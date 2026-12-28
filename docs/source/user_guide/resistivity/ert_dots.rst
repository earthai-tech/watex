.. _guide-ert-dots:

ERT: Points that help to read a section
=======================================

On the sections of RES2DINV, small white points cross the colors from one side to the other. They lead your eye along a row. In WATex,
the option ``section_dots`` draws rows of points too, and you choose what they tell you. There are none by default.

Choose by your question
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - Your question
     - ``section_dots=``
     - Points
   * - Is this layer horizontal or inclined?
     - ``"elevation"``
     - Straight across the section, at round elevations
   * - How deep must I drill here?
     - ``"depth"``
     - At round depths under the ground surface, with their number
   * - Did the line really measure this part?
     - ``"measured"``
     - One for each measurement, at its pseudo-depth
   * - How does it compare with my RES2DINV section?
     - ``"res2dinv"``
     - One between two electrodes, in rows that become straight with depth
   * - How did WATex cut the ground?
     - ``"blocks"`` or ``True``
     - The center of each block

The option is for all the sections: :class:`~watex.ERT`, :class:`~watex.IP`, :class:`~watex.SIP` and :class:`~watex.SSIP`.

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=24)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(900)
   >>> rho[mesh.box(depth=(0, 8))] = 120
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   >>> ert = wx.ERT().fit(line)
   >>> with wx.option_context(section_dots="elevation"):
   ...     ax = ert.plot("section")

``wx.option_context`` changes one figure. To keep your choice for the session, write
``wx.set_options(section_dots="elevation")`` once, and ``wx.set_options(section_dots=False)`` to remove the points.

Read the same section three times
---------------------------------

.. figure:: /images/user_guide/ert_dots.png
   :alt: One section under hills, with rows of elevation, then rows of depth, then a point for each measurement.
   :align: center
   :width: 100%

   Simulated line under hills. The true top of the rock is horizontal, at 245 m.

**With the elevations**, the limit between the weathered layer and the rock (the yellow band) stays between 238 and 245 m, from one side
to the other. The top of the rock is nearly horizontal, and the hills are only in the ground above it.

**With the depths**, you read what a driller needs: this limit is at 29 m in the valley, at 230 m, and at 34 m on the hill, at 360 m. The
true depths are 23 and 34 m. So keep a margin of some metres: a section gives a limit, not its exact depth.

**With the measurements**, you see where the colors come from data. Near the sides and at the bottom, the points are farther apart. A
limit between two points far apart is mostly a choice of the inversion.

.. tip::

   Use them in this order: ``"elevation"`` to understand the layers, ``"measured"`` to know what you can trust, and
   ``"depth"`` to write the depth of the borehole in the report.

With ``"elevation"`` and ``"depth"``, there is a point under each electrode, so you read the distance too. On a flat ground,
both give the depths.

Change the points
-----------------

A dictionary changes one of the styles:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - Meaning
   * - ``style``
     - One of the five styles of the first table: ``"blocks"`` by default
   * - ``step``
     - Metres between two rows, for ``"elevation"`` and ``"depth"`` only. WATex chooses a round number by default
   * - ``marker``
     - A marker of Matplotlib, such as ``"o"``, ``"s"``, ``"D"`` or ``"+"``
   * - ``size``
     - Width of a point, in points of the printer (72 are one inch)
   * - ``color``
     - Color of the points
   * - ``edge``, ``edge_width``
     - Color and width of the line around each point, so that it is seen on light and on dark colors
   * - ``alpha``
     - From 0 (not seen) to 1

.. figure:: /images/user_guide/ert_dots_own.png
   :alt: The same section with black points each 5 metres, yellow diamonds each 20 metres of depth, the points of RES2DINV, and the blocks.
   :align: center
   :width: 100%

   Four other choices on the same section.

The first two sections of the figure:

.. code-block:: pycon

   >>> fine = {
   ...     "style": "elevation",
   ...     "step": 5,
   ...     "color": "black",
   ...     "edge": "white",
   ...     "size": 2.5,
   ... }
   >>> drill = {
   ...     "style": "depth",
   ...     "step": 20,
   ...     "marker": "D",
   ...     "color": "yellow",
   ...     "size": 4.5,
   ... }
   >>> for dots in (fine, drill):
   ...     with wx.option_context(section_dots=dots):
   ...         ax = ert.plot("section")

The last one shows the blocks with their exact values:

.. code-block:: pycon

   >>> with wx.option_context(section_dots="blocks", section_fill="blocks"):
   ...     ax = ert.plot("section")

A wrong name or value is refused at once, with the names that exist.

What the points do not say
--------------------------

- **The deep rows of RES2DINV are not at one elevation.** We measured them on five published sections with hills
  (:ref:`guide-ert-res2dinv`). They are straight, but they follow the general slope of the line, so the same row is several metres
  higher at one end. To compare elevations, use ``"elevation"``.
- **A pseudo-depth is only an approximate place.** Each measurement sees a large volume of ground. A part without points is
  less sure, but it is not empty of information.
- **The points do not make a section more exact.** To know how sure a value is, see :meth:`~watex.ERT.explore`.

The other options of the look of the sections are in :ref:`guide-ert-blocks`.

.. code-dropdown:: /../scripts/generate_user_guide_ert_dots.py
   :language: python
   :title: View the script of the figures on this page
