.. _guide-view3d:

Sections of several lines in 3D
===============================

When you have several lines, one figure for each is hard to follow. :class:`~watex.View3D` puts them at their places on the map, as a fence. It can also cut them at some
depths, as maps one over the other. You turn the figure with the mouse, and save it as a picture or as a web page.

Drag this one to turn it, and use the wheel to enlarge it. Its buttons show the maps at some depths and the whole site:

.. raw:: html

   <iframe class="wx-view3d" src="../../_static/view3d/valley.html" title="Four lines over a buried valley" loading="lazy"></iframe>

These are four lines over a buried valley, with all the options of this page. The page is one file that anyone can open, without internet and without WATex. One line of code makes it:

.. code-block:: python

   wx.View3D(lines).save("lines.html")

Lines and their places
----------------------

Each line needs a fitted :class:`~watex.ERT` or :class:`~watex.IP`, and its path: the coordinates (easting, northing) in metres, from the first electrode to the last one. Two points are enough for a straight line.
A table with the columns ``easting`` and ``northing`` works too, such as the points of a GPS from :func:`~watex.read_waypoints`.

On this page, the ground is simulated: a valley of wet sand, 14 m deep, in a hard rock.

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=5)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> def rock_top(x, y):
   ...     away = (x - 35 - 0.45 * y) / 22
   ...     return 3 + 11 * np.exp(-(away**2))
   >>> def measure(start, end):
   ...     cells = mesh.centers
   ...     part = cells["x"].clip(0, 115) / 115
   ...     x = start[0] + part * (end[0] - start[0])
   ...     y = start[1] + part * (end[1] - start[1])
   ...     rock = cells["depth"] > rock_top(x, y)
   ...     ground = wx.Ground2D(mesh, np.where(rock, 1200, 80))
   ...     return wx.ERT().fit(ground.simulate(plan, random_state=0))
   >>> places = {f"L{y}": [(0, y), (115, y)] for y in (0, 40, 80)}
   >>> places["C1"] = [(45, -15), (45, 100)]
   >>> lines = {name: (measure(*ends), ends) for name, ends in places.items()}

Fence of sections
-----------------

.. code-block:: pycon

   >>> view = wx.View3D(lines)
   >>> view
   View3D(4 lines, 3 crossings, 0 boreholes)
   >>> ax = view.plot()

WATex chooses the angle that shows the sections best, and says on the figure how many times the heights are larger than the distances. The yellow lines are the places where two lines
cross:

.. code-block:: pycon

   >>> view.crossings[["line", "x", "other", "other_x"]].round(1)
     line     x other  other_x
   0   L0  45.0    C1     15.0
   1  L40  45.0    C1     55.0
   2  L80  45.0    C1     95.0

In a window or in a notebook with ``%matplotlib widget``, drag the figure to turn it, and use the wheel to enlarge it. To choose yourself:

.. code-block:: pycon

   >>> ax = view.plot(lines=["L40", "C1"], view=(35, -60))

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Option of ``plot``
     - What it does
   * - ``lines``
     - Draws only these lines. Leave out the ones in front when they hide the others
   * - ``view``
     - The angle over the ground, then the angle around it. -90 looks from the south, 0 from the east
   * - ``distances``
     - ``False`` takes the distances out of the lines

Parallel sections, well spaced
------------------------------

Parallel lines can be too close to each other for a figure: the section in front hides the next one. ``spacing`` is the distance to draw between them. ``"auto"`` chooses it, with heights that leave room, and ``frame="box"``
adds the coordinates and a scale bar:

.. code-block:: pycon

   >>> parallel = wx.View3D(
   ...     lines, fractures={"F1": {"L0": 35, "L40": 53, "L80": 71}}
   ... )
   >>> ax = parallel.plot(
   ...     lines=["L0", "L40", "L80"], spacing="auto", frame="box"
   ... )

.. figure:: /images/user_guide/view3d_spaced.png
   :alt: Three parallel sections one behind the other, in a box with coordinates, a scale bar and a fracture that joins them.
   :align: center
   :width: 100%

   The three parallel lines. The dashed line follows the axis of the valley from one section to the next.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Option of ``plot``
     - What it does
   * - ``spacing``
     - The distance to draw, in metres: lines 20 m apart can be drawn 100 m apart. Without it, the true distance
   * - ``align``
     - ``"map"`` keeps the places. ``"start"``, ``"middle"`` and ``"end"`` put these points side by side, to compare the lines
   * - ``frame``
     - ``"ruler"`` for the heights only, ``"box"`` for coordinates and a scale bar, ``"none"`` for nothing
   * - ``depth``
     - Draws the sections down to this depth only
   * - ``flat``
     - ``True`` leaves out the topography, and all the lines start at 0

When the drawn distance is not the true one, the figure says both, and the box has distances in place of coordinates. ``fractures`` takes the distance of each fracture on the lines that it cuts, or points with the distance and the depth if it is
not vertical.

Maps at some depths
-------------------

.. code-block:: pycon

   >>> ax = view.plot("slices", depths=[2, 6, 10, 14])

.. figure:: /images/user_guide/view3d_maps.png
   :alt: Four maps, from 2 to 14 m deep. The valley is a conductive band that becomes narrower with the depth.
   :align: center
   :width: 100%

   The valley becomes narrower with the depth.

The depths are under the ground, not under a level. Between the lines, the colors are estimated by :func:`~watex.make_block`, which also says how far you can trust them:

.. code-block:: pycon

   >>> round(view.block.factor, 1)
   1.7

It is the usual error on a line that was hidden from the others. Over 2, do not use the maps between the lines.

Ground surface, sections and volume
-----------------------------------

``"site"`` shows the whole site in one figure: the ground with its hills on top, the sections under it at their places, and the volume between the lines at the bottom. Give the elevations as a table with the columns
``easting``, ``northing`` and ``elevation``, from a GPS, a level or an elevation model:

.. code-block:: pycon

   >>> x, y = np.meshgrid(np.arange(-20, 141, 10), np.arange(-30, 121, 10))
   >>> x, y = x.ravel(), y.ravel()
   >>> valley = np.exp(-(((x - 35 - 0.45 * y) / 40) ** 2))
   >>> hills = pd.DataFrame(
   ...     {
   ...         "easting": x,
   ...         "northing": y,
   ...         "elevation": 130 - 14 * valley + 0.06 * y,
   ...     }
   ... )
   >>> site = wx.View3D(lines, topography=hills)
   >>> ax = site.plot("site")

.. figure:: /images/user_guide/view3d_site.png
   :alt: Ground surface with contours of elevation, four sections under it, and a volume with an open corner.
   :align: center
   :width: 90%

   The same four lines, with the ground over them and the volume under them.

- The front corner of the volume is open, to see inside. Another ``view`` opens another corner.
- ``parts`` keeps only what you need, such as ``parts=["surface", "sections"]`` when the lines are far from each other.
- Contours and colors of the surface are elevations, not resistivities.
- The volume is estimated between the lines. When the lines are close, invert them together with :class:`~watex.ERT3D`, and give its block: ``wx.View3D(ert.block_, topography=hills)``. See :ref:`guide-volume`.

Here ``topography`` only places the lines. If the ground is not flat, each line also needs its elevations in its inversion.

Boreholes, limits and roads
---------------------------

The colors are resistivities, not rocks. Add what you know from elsewhere, to see if both agree:

.. code-block:: pycon

   >>> holes = pd.DataFrame(
   ...     {
   ...         "name": ["B1", "B1", "B2", "B2"],
   ...         "easting": [53, 53, 85, 85],
   ...         "northing": [40, 40, 0, 0],
   ...         "top": [0, 14, 0, 3],
   ...         "bottom": [14, 20, 3, 15],
   ...         "rock": ["Sand", "Granite", "Sand", "Granite"],
   ...     }
   ... )
   >>> x = np.arange(0, 116, 5.0)
   >>> limits = {
   ...     f"L{y}": np.column_stack([x, rock_top(x, y)]) for y in (0, 40, 80)
   ... }
   >>> view = wx.View3D(
   ...     lines,
   ...     boreholes=holes,
   ...     marks={"Top of the rock": limits},
   ...     plan={"Road": [(100, -15), (75, 100)]},
   ... )
   >>> ax = view.plot()

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Option
     - What you give
   * - ``boreholes``
     - One row for each layer: ``name``, ``easting``, ``northing``, ``top``, ``bottom`` and ``rock``. Usual rocks have a color, and ``rock_colors`` changes it
   * - ``marks``
     - Faults or limits. For each line, points with the distance on the line and the depth
   * - ``plan``
     - Roads, houses or rivers, as points (easting, northing)
   * - ``height``
     - How many times the heights are larger. Use 1 for a report on a slope
   * - ``name``
     - ``"chargeability"`` or ``"phase"``, if the lines are :class:`~watex.IP`

Pictures and web pages
----------------------

.. code-block:: pycon

   >>> file = view.save("lines.png", dpi=300)
   >>> file = view.save("maps.pdf", "slices", depths=[2, 6, 10, 14])
   >>> file = view.save("lines.html", title="Buried valley")

The web page is one file of 1 to 3 MB, with the sections, the maps and the whole site. Send it by mail, or put it on a site: it turns on a computer or a phone. It is the one at the top of this page.

For the polarization, fit the lines with :class:`~watex.IP` and give ``name="chargeability"``:

.. code-block:: python

   wx.View3D(lines, name="chargeability").save("chargeability.html")

The study :ref:`example-parallel` has both pages for the same lines.

The picture has the same options as the page:

.. figure:: /images/user_guide/view3d_fence.png
   :alt: Four sections that cross on a map, with two boreholes, the top of the rock and a road.
   :align: center
   :width: 100%

   The same four lines, saved as a picture.

Script for your own lines
-------------------------

Change the names of the files. The table ``places.csv`` has the columns ``line``, ``easting`` and ``northing``, with two points or more for each line:

.. code-block:: python

   import pandas as pd
   import watex as wx

   places = pd.read_csv("places.csv")
   lines = {}
   for name, path in places.groupby("line", sort=False):
       lines[name] = (wx.ERT().fit(f"{name}.dat"), path)
   view = wx.View3D(lines)
   print(view.crossings)
   view.save("lines.html", title="My survey")

If the place of each electrode was surveyed, use ``with_electrodes`` as in :ref:`tutorial-landslide-lines`.

.. admonition:: Before you trust the figure

   - Look first at each section alone, with its misfit. The 3D figure does not show a bad line.
   - Two lines must have the same colors where they cross. If not, check the coordinates and the direction of each line.
   - Each line is inverted alone, in two dimensions. A body beside a line can appear under it.

For the volume of a body and the best place to drill, continue with :ref:`guide-block`. The tutorial :ref:`tutorial-landslide` uses this page with real lines, and :ref:`SBC <app-fence>` has the same view without
Python.

.. code-dropdown:: /../scripts/generate_user_guide_view3d.py
   :language: python
   :title: View the script of the figures on this page
