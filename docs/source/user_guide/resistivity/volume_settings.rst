.. _guide-volume-settings:

3D ERT: Known ground and settings
=================================

Two boreholes and an excavation often say more than another hundred measurements. Give what you know to :class:`~watex.ERT3D`, and the rest of the volume becomes better too.

.. figure:: /images/user_guide/volume_known.png
   :alt: Resistivity against depth at two places. Without the boreholes it grows slowly. With the top of the rock, it stays at the value of the soil down to the limit and then grows fast.
   :align: center
   :width: 85%

   Simulated soil of 60 ohm.m over a rock of 1000 ohm.m, whose top goes from 4 m in the west to 8 m in the east. The misfit is about 3 % in both cases: the measurements alone can not choose.

A limit that you know
---------------------

A border is a surface where the ground can change suddenly. Three points or more give the top of the rock. Two points on the map give a vertical fault:

.. code-block:: pycon

   >>> import watex as wx
   >>> top = [(0, 0, 4), (50, 0, 8), (0, 25, 4), (50, 25, 8)]
   >>> settings = wx.VolumeSettings(borders=[top])
   >>> fault = wx.VolumeSettings(borders=[[(0, 0), (40, 35)]])

.. code-block:: pycon

   >>> rock = wx.KnownVolume(1000, depth=(top, None))
   >>> plan = wx.make_site_survey(rows=6, columns=11, spacing=5)
   >>> site = wx.Ground3D(60, zones=[rock]).simulate(
   ...     plan, noise=0.01, random_state=0
   ... )
   >>> model = wx.ERT3D(error=0.01, settings=settings).fit(site)
   >>> deep = model.block_.at(10, 12.5)["resistivity"].iloc[-1]
   >>> bool(deep > 500)
   True

Without the border, this value is about 290 ohm.m.

A value that you know
---------------------

:class:`~watex.KnownVolume` is a box, or any shape on the map with ``corners``, between two depths. The volume stays near its value, and the ground around it follows as far as the data allow. ``error`` says how
sure you are: 0.01 is nearly fixed, 0.5 only a hint. With ``sharp=True`` the zone ends at its limits.

.. code-block:: pycon

   >>> fill = wx.KnownVolume(25, easting=(0, 20), depth=(0, 3), sharp=True)
   >>> settings = wx.VolumeSettings(zones=[fill], bounds=(5, 5000))

How far to trust it
-------------------

.. code-block:: python

   model = wx.ERT3D(depth=30).fit(site)
   block = model.find_reach()
   block.plot_depths([5, 15, 25], name="voi")
   sure = block.trusted()

``block_`` has three properties beside the resistivity:

- ``sensitivity``: how much the measurements see each cell.
- ``resolution``: near 1 where a cell is known alone, near 0 where it is only the mean of its neighbors.
- ``voi``, after :meth:`~watex.ERT3D.find_reach`: near 0 where the data decide, near 1 where the first guess does. A usual limit is 0.2. It needs two more inversions.

Give a ``depth`` larger than the default first. By default the block ends at the deepest measurement, and the whole of it is often below this limit.

The settings of RES3DINV
------------------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - In RES3DINV
     - In WATex
   * - Robust or smooth inversion
     - ``ERT3D(style="blocky")`` or ``"smooth"``, and ``robust``
   * - Vertical to horizontal filter
     - ``flatness`` of :class:`~watex.ERT3D`
   * - Damping factor, higher for the first layer or with depth
     - ``smoothing``, ``first_smoothing``, ``deep_smoothing``
   * - Different filters along x and y, against stripes
     - ``across_smoothing``
   * - Thickness of the layers, blocks of half the spacing
     - ``layers``, ``first_layer``, ``layer_growth``, ``block_width``
   * - Limits of the resistivity
     - ``bounds``
   * - Reference model
     - ``start`` and ``stay``
   * - Finer mesh
     - ``cells``
   * - Convergence limit
     - ``enough`` and ``max_iter``
   * - Negative apparent resistivity
     - ``negative``
   * - Settings of the IP
     - ``ip_smoothing``, ``ip_style`` and ``ip_bounds``, for :class:`~watex.IP3D`

Change one at a time, and keep a change only if you know why it should help. ``error`` is the one that matters most: too large, and the inversion stops before it has seen the deep ground; too
small, and it draws the noise.

What it does not do
-------------------

- A wrong border is followed too, and the misfit hardly shows it. Use only what a borehole or a trench found.
- ``resolution`` is an estimate, from a part of the calculation. Compare its values inside of one volume, not between two sites.

.. paper:: Oldenburg and Li (1999)
   :doi: 10.1190/1.1444545

   Oldenburg, D. W., and Li, Y. (1999). Estimating depth of investigation in DC resistivity and IP surveys. *Geophysics*, **64**, 403–416.

.. code-dropdown:: /../scripts/generate_user_guide_volume_sites.py
   :language: python
   :title: View the script of the figure on this page
