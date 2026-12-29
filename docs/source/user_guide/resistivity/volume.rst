.. _guide-volume:

3D inversion of close lines
===========================

A section supposes that the ground does not change across the line. With lines close to each other, this is not needed any more: :class:`~watex.ERT3D` finds one ground, which changes in
all directions, from all the measurements together. The result is a block, to draw with an open corner or to search with :class:`~watex.TargetBodies`.

.. figure:: /images/tutorials/gravel/block.png
   :alt: Block of the ground with an open corner. A red layer of gravel lies under blue clay.
   :align: center
   :width: 85%

   Thirteen parallel lines, 10 m apart, from the tutorial :ref:`tutorial-gravel`.

When to use it
--------------

.. list-table::
   :header-rows: 1
   :widths: 46 54
   :class: wx-choose

   * - Your lines
     - What to use
   * - Parallel, and at most 4 electrode spacings apart
     - :class:`~watex.ERT3D`
   * - A grid of lines in two directions, as close as that
     - :class:`~watex.ERT3D`
   * - Electrodes anywhere: on a grid, in boreholes, under water, in a tank
     - :class:`~watex.ERT3D`, see :ref:`guide-volume-sites`
   * - Far from each other, or only two or three that cross
     - :class:`~watex.ERT` for each line, then :func:`~watex.make_block` (:ref:`guide-block`) or :class:`~watex.View3D` (:ref:`guide-view3d`)

The limit of 4 spacings comes from the `report on Marfield Quarry <https://nora.nerc.ac.uk/id/eprint/8649/1/CR08040N.pdf>`__ (Chambers et al., 2008). :ref:`tutorial-gravel-plan` shows what is lost
with fewer lines.

Lines and places
----------------

Each line has a survey, or the name of its file, and its path on the map in metres. Here the clay is 4 m thick in the west and 10 m in the east:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> plan = wx.make_survey("wenner", n_electrodes=20, spacing=5)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> lines = {}
   >>> for i, clay in enumerate((4, 5.5, 7, 8.5, 10)):
   ...     rho = np.where(mesh.centers["depth"] < clay, 40, 400)
   ...     line = wx.Ground2D(mesh, rho).simulate(plan, random_state=i)
   ...     lines[f"L{i}"] = (line, [(10 * i, 0), (10 * i, 95)])

Any electrode array can be used, and the lines can have different ones.

Inversion
---------

.. code-block:: pycon

   >>> model = wx.ERT3D(style="blocky").fit(lines)
   >>> round(model.misfit_, 1), model.n_data_
   (3.1, 210)
   >>> model.lines_.round(1)
         n_data  misfit  doubtful
   line
   L0        42     2.9       0.0
   L1        42     3.5       2.4
   L2        42     2.9       0.0
   L3        42     3.0       0.0
   L4        42     3.2       0.0

``lines_`` has one row for each line. If one of them has a larger misfit or more doubtful measurements than the others, check its place, its direction and its contacts first.

``block_`` is a :class:`~watex.GroundBlock`. Here is the ground under two places, 7 m deep. In the west it is rock, in the east still clay:

.. code-block:: pycon

   >>> def read(east):
   ...     under = model.block_.at(east, 47)
   ...     return round(float(np.interp(7, under["depth"], under["resistivity"])))
   >>> read(0), read(40)
   (358, 61)

Chargeability in 3D
-------------------

When the lines have IP, use :class:`~watex.IP3D` in the same way. The block then has the chargeability, or the phase, beside the resistivity. The
tutorial :ref:`tutorial-ore` does it on nine lines, up to the borehole.

Drawing and files
-----------------

.. code-block:: pycon

   >>> ax = model.plot()
   >>> ax = model.plot(cut=False, view=(35, 120))
   >>> path = model.block_.save("clay.vtk")

The file ``.vtk`` opens in ParaView. For the volume of a body, see :ref:`guide-block`: :class:`~watex.TargetBodies` takes ``model.block_``.

Time and memory
---------------

The time grows with the number of electrodes and of measurements. The 13 lines of the tutorial, with 12,246 measurements, take one to three minutes and less than 3 GB of memory. A site with 577 electrodes over
hills takes about 5 minutes and 8 GB. See :ref:`guide-volume-large` for larger ones. With more than 20,000 measurements, those that are sums of others are left out.

Noisy field lines can stop the calculation far from the data. WATex then begins again from a smoother ground, and says so with ``verbose=2``. Take out the bad measurements first, with :class:`~watex.DataProcessor`.

What it does not do
-------------------

- The resistivity and the IP are found in 3D, with this class and :class:`~watex.IP3D`. For SIP and SSIP, invert each line and join them.
- The ground more than 4 electrode spacings from a line is only a guess. It is pale in the block, and empty in the maps of :class:`~watex.View3D`.
- The ground outside of the lines is not known. The ends of the lines and the corners are the weakest parts.
- Limits become gradual with depth. The base of a layer is less certain than its top: check it with a borehole.

Method
------

Finite elements calculate the potential in 3D, with the topography. A site is cut in halves again and again, so that a large one stays possible. The inversion looks for the smoothest ground that explains the data, as :class:`~watex.ERT` does. It favors
layers that go on from one line to the next, because no electrode is between them. ``flatness`` changes this: use less than 1 for a dike.

.. paper:: Loke and Barker (1996)
   :doi: 10.1111/j.1365-2478.1996.tb00162.x

   Loke, M. H., and Barker, R. D. (1996). Practical techniques for 3D resistivity surveys and data inversion. *Geophysical Prospecting*, **44**, 499–523.

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   volume_sites
   volume_settings
   volume_boreholes
   volume_large
   volume_dates
   volume_res3dinv
