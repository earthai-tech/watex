.. _guide-read-mining:

Files of Leapfrog and AutoCAD
=============================

A mine often has a model of its site before you measure. :func:`~watex.read_model` opens it: the ground, the rocks, the faults, the pit and the
boreholes, with their values.

.. list-table::
   :header-rows: 1
   :widths: 14 40 46

   * - File
     - From
     - WATex reads
   * - ``.omf``
     - Leapfrog, and the programs that write the Open Mining Format 0.9
     - Points, lines, surfaces and block models, with their values
   * - ``.dxf``
     - AutoCAD and nearly all the other programs, in text
     - The points, texts, lines, arcs, faces and blocks of each layer

A ``.dwg`` drawing and a Leapfrog project do not open. In AutoCAD, use *Save As* and choose DXF. In Leapfrog, export as OMF.

Open a file
-----------

Make a small file first, to try. It has three simulated lines and one borehole:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=20, spacing=20)
   >>> x = np.linspace(0, 380, 20)
   >>> hill = pd.DataFrame({"x": x, "elevation": 300 + 30 * np.sin(x / 90)})
   >>> plan = plan.with_topography(hill)
   >>> ground = wx.Ground2D(wx.Mesh2D.from_survey(plan), 300)
   >>> ert = wx.ERT().fit(ground.simulate(plan, random_state=0))
   >>> block = wx.make_block(
   ...     {
   ...         f"L{y}": (ert, [(412000, 765000 + y), (412380, 765000 + y)])
   ...         for y in (0, 60, 120)
   ...     },
   ...     cell=20,
   ... )
   >>> assays = pd.DataFrame(
   ...     {"hole": "D1", "from": [0, 20, 40], "to": [20, 40, 60], "Cu": [0.1, 0.9, 0.4]}
   ... )
   >>> collars = pd.DataFrame(
   ...     {
   ...         "hole": ["D1"],
   ...         "easting": [412200],
   ...         "northing": [765060],
   ...         "elevation": [324],
   ...         "azimuth": [90],
   ...         "dip": [60],
   ...     }
   ... )
   >>> holes = wx.Boreholes({"assays": assays}, collars)
   >>> path = wx.write_model({"Site": block, "Mine": holes}, "mine.omf")

Open it, and look at what it holds:

.. code-block:: pycon

   >>> site = wx.read_model("mine.omf")
   >>> site
   SiteModel(mine: 1 set of points, 2 sets of lines, 4 surfaces, 1 block model)
   >>> site.summarize()[["kind", "count"]]
                      kind  count
   name                          
   Site block       blocks   9940
   Site ground     surface    280
   Site line L0    surface    412
   Site line L60   surface    412
   Site line L120  surface    412
   Mine boreholes   points      1
   Mine paths        lines      6
   Mine assays       lines      3

``site["Mine assays"]`` is a table, with the coordinates and the values. ``site.log`` says what was left out, and ``site.plot()`` draws the map.

Topography of your line
-----------------------

You do not need to level a line again if the mine has its ground. Give the ends of the line, or the GPS points along it:

.. code-block:: pycon

   >>> ends = [(412100, 765010), (412200, 765110)]
   >>> hill = site.find_ground("Site ground", ends, spacing=20)
   >>> hill.head(3).round(1)
         x  elevation
   0   0.0      326.5
   1  17.7      328.2
   2  35.4      329.2

Then use it with ``wx.read_ert("line.dat", topography=hill)``. The distances are horizontal.

Boreholes of the mine
---------------------

The samples of a borehole are pieces of lines in these files. :meth:`~watex.SiteModel.to_boreholes` finds their depths and their directions again:

.. code-block:: pycon

   >>> holes = site.to_boreholes("Mine assays")
   >>> holes.tables["samples"]
     hole  from    to   Cu
   0   D1   0.0  20.0  0.1
   1   D1  20.0  40.0  0.9
   2   D1  40.0  60.0  0.4

They are :class:`~watex.Boreholes`, so they can go to an :ref:`ore estimate <guide-ore>` with ``holes.to_drillholes("Cu")``.

Geology on your section
-----------------------

:meth:`~watex.SiteModel.plot_cut` cuts the surfaces along a line. Give it the axes of your section, and you see if the resistivity follows the rocks that
the mine knows:

.. code-block:: python

   ax = ert.plot("section")
   site.plot_cut(ends, ["Basement", "Cover"], ax=ax)

The line must have its topography, since both are drawn in elevation.

.. figure:: /images/getting_started/read_mining_files.png
   :alt: Left, the map of a deposit with its boreholes. Right, its rocks cut along a line.
   :align: center
   :width: 100%

   Wolfpass, an example of Leapfrog: 55 boreholes, 8,583 samples and the rocks. Left: the map, with the line in black. Right: the rocks along
   this line. File from `omfvista <https://github.com/OpenGeoVis/omfvista>`__ (BSD license).

Before you use the file
-----------------------

- **Coordinates.** The file does not say its system. If your line is beside the model, WATex says so. Compare one point that you know.
- **Units.** A drawing can say millimetres and be in metres. WATex tells you, and changes nothing.
- **Folded surfaces.** ``find_heights`` gives the highest place. For the ground, use the topography, and not a closed body.
- **Missing values.** Some mines write -1 or -0.01 for a sample that was not analyzed. Take them out first.
- **Geology is a model too.** Between the boreholes, a surface is a drawing. Where your section does not agree, neither is surely right.

Checks
------

The values and the places of the Wolfpass file are the same as those of another reader, ``omfvista``. The depths that come back put each
sample less than 1 cm from its place. For the drawings, we compared 14 kinds of entities with ``ezdxf``, also in blocks that
are turned, in three versions of AutoCAD, and opened four public drawings: a mine blast, faults, a cliff and a landslide.

To write such files, see :ref:`guide-mining`.

.. code-dropdown:: /../scripts/generate_getting_started_read_mining.py
   :language: python
   :title: View the script of the figure on this page
