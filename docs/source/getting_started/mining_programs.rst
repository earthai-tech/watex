.. _guide-mining:

Results in Leapfrog, AutoCAD and other 3D programs
==================================================

A mine or an engineering office already has its own 3D program. :func:`~watex.write_model` gives it the results of WATex in one file, at their
true places: sections, blocks, ore, rock of a quarry and boreholes.

.. list-table::
   :header-rows: 1
   :widths: 14 43 43

   * - File
     - For
     - It holds
   * - ``.omf``
     - Leapfrog, and the programs that read the Open Mining Format 0.9
     - Everything, with the values and the colors
   * - ``.dxf``
     - AutoCAD, and nearly all the programs of mines and civil works
     - Surfaces, sections and lines. A section has one layer for each color

Choose ``.omf`` when the program reads it. No other package is needed.

A site to try
-------------

Three simulated lines cross a polarized body, and four boreholes have copper assays. The places are in metres:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=20, spacing=20)
   >>> x = np.linspace(0, 380, 20)
   >>> hill = pd.DataFrame({"x": x, "elevation": 300 + 30 * np.sin(x / 90)})
   >>> plan = plan.with_topography(hill)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> ore = mesh.box(x=(150, 230), depth=(15, 60))
   >>> ground = wx.Ground2D(mesh, mesh.fill(900), chargeability=np.where(ore, 90, 5))
   >>> line = wx.IP().fit(ground.simulate(plan, random_state=0))
   >>> block = wx.make_block(
   ...     {
   ...         f"L{y}": (line, [(412000, 765000 + y), (412380, 765000 + y)])
   ...         for y in (0, 60, 120)
   ...     },
   ...     cell=20,
   ... )
   >>> collars = pd.DataFrame(
   ...     {
   ...         "hole": ["D1", "D2", "D3", "D4"],
   ...         "easting": [412170, 412210, 412190, 412270],
   ...         "northing": [765000, 765060, 765120, 765060],
   ...         "elevation": [328, 322, 326, 304],
   ...         "azimuth": [90, 90, 0, 0],
   ...         "dip": [60, 70, 90, 90],
   ...     }
   ... )
   >>> assays = pd.DataFrame(
   ...     [
   ...         (hole, top, top + 4, 1.0 if hole != "D4" and 15 < top < 60 else 0.05)
   ...         for hole in collars["hole"]
   ...         for top in range(0, 80, 4)
   ...     ],
   ...     columns=["hole", "from", "to", "Cu"],
   ... )
   >>> holes = wx.Boreholes({"assays": assays}, collars=collars)
   >>> found = wx.OreEstimate(cutoff=0.3, density=2.7)
   >>> found = found.fit(block, holes.to_drillholes("Cu"))

Write the file
--------------

Give a name to each result. The other program shows these names:

.. code-block:: pycon

   >>> items = {
   ...     "Copper": found,
   ...     "Holes": holes,
   ...     "To drill": found.plan_boreholes(2),
   ... }
   >>> wx.write_model(items, "site.omf").name
   'site.omf'

In Leapfrog Geo, import the file as an OMF file. The blocks, the meshes, the lines and the points go to their own folders.

.. figure:: /images/getting_started/mining_programs.png
   :alt: Three sections under a hill, the ore body and the boreholes in a 3D viewer.
   :align: center
   :width: 95%

   The file above, opened by another program, PyVista. The sections show the chargeability. Red: the cells with ore, one chance in two or
   more. Black: the boreholes. Blue: the next ones to drill.

What you can write
------------------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Result
     - In the file
   * - A section and its path: ``(ert, [(0, 0), (155, 0)])``
     - The section upright, also when the line turns
   * - :class:`~watex.GroundBlock`, as ``block_`` of :class:`~watex.ERT3D`
     - The cells, the ground surface and each line
   * - :class:`~watex.TargetBodies`
     - Each body as a closed surface, and the chance in each cell
   * - :class:`~watex.OreEstimate`
     - The ore as a closed surface, the expected grade and the chance of ore in each cell
   * - :class:`~watex.QuarryEstimate`
     - The top of the good rock with its highest and deepest limits, and the pit
   * - :class:`~watex.Boreholes`
     - The collars, the true paths, and each table: rocks, assays
   * - A table with ``easting``, ``northing`` and ``elevation``
     - Places. With ``azimuth``, ``dip`` and ``length``: boreholes to drill

Before you send the file
------------------------

- **Coordinates.** Use metres, in the system of the mine, such as UTM. The file does not say which system it is: write it in your message.
- **Volumes.** A body is made of whole cells, so its surface has steps. Its volume in the other program is the one that WATex gives.
- **Hills.** The cells of WATex follow the ground, and those of the file are flat. On a slope, a value can move by half a layer.
- **Doubt.** Show the chance beside the grade. The other program draws a grade as if it were sure.
- **Empty cells.** Where the lines do not reach, the value is empty (NaN). Hide these cells.

Checks
------

The official library of the format reads the files and finds them valid. In the cells that a second program read, all the values were the right
ones, and the volumes were those of WATex. ``ezdxf`` finds no error in the DXF files.

.. important::

   We could not open a file in Leapfrog or AutoCAD itself. If yours refuses one, please `tell us <https://github.com/earthai-tech/watex/issues>`__.
