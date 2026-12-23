.. _guide-maps:

Maps of lines and sites
=======================

A table of coordinates hides mistakes. On a map, you see at once that a line crosses a river, that two sites are the same place, or that a
whole survey landed in the forest. :func:`~watex.plot_map` draws stations, lines and sites, alone or on a satellite image.

First map
---------

The table needs ``easting`` and ``northing`` in metres. Usual names such as ``x`` and ``y`` are found too. The three profiles of Tankesse have
such coordinates:

.. code-block:: pycon

   >>> import watex as wx
   >>> stations = wx.datasets.load_tankesse()
   >>> stations.head(3)
      station  easting  northing  resistivity  line
   0        0   382741    896203           79     1
   1       10   382743    896193           62     1
   2       20   382747    896184           51     1
   >>> ax = wx.plot_map(stations, color="resistivity", log=True)

The column ``line`` joins the stations of each profile and writes its number at the first one. ``color`` can be a column of numbers, as here, or of
names, such as the rock. ``log=True`` suits the resistivity.

Satellite image
---------------

Add the image with two options. It needs the internet, and the package ``pyproj``: ``pip install "watex[geo]"``.

.. code-block:: python

   wx.plot_map(
       stations,
       color="resistivity",
       log=True,
       crs=32630,
       background="satellite",
   )

.. figure:: /images/user_guide/site_maps.png
   :alt: The profiles of Tankesse, alone and on a satellite image.
   :align: center
   :width: 100%

   The three profiles of Tankesse, colored by the apparent resistivity. Left: without a background. Right: on a satellite image.
   Image: Esri, Vantor, Earthstar Geographics, and the GIS User Community.

``crs`` says what the coordinates mean, with a number called EPSG code. A GPS usually gives one of these two:

- **UTM metres.** The code is 32600 plus the zone in the north, and 32700 plus the zone in the south. Côte d'Ivoire is in the zones 29 and 30, so
  32629 or 32630.
- **Degrees.** Call the columns ``longitude`` and ``latitude``. No ``crs`` is needed, and the map is drawn in metres.

If you know the position of the village only, ask for the code:

.. code-block:: pycon

   >>> from watex.utils.geo import utm_epsg
   >>> utm_epsg(latitude=8.1, longitude=-4.1)
   32630

Lines beside their true place
-----------------------------

Sometimes the lines have the right form, and lie 80 m beside the field where the team worked. The coordinates are then in another system, often an old national one.
Try these in order:

1. Look for the name of the system in the report, and give its code to ``crs``.
2. If nobody knows it, find a road or a house that is on the report and on the image, and measure the distance between them.
3. Give this distance to ``shift``, in metres to the east and to the north: ``shift=(80, -15)``.

The image moves, and the axes keep your coordinates. Write the shift in the report, and do not send a drilling machine to such coordinates before a
check in the field.

Coordinates in China
--------------------

Chinese surveys come in three systems. Each has a code for every central meridian, for example 114°E in most of Hunan and Hubei:

.. list-table::
   :header-rows: 1
   :widths: 26 16 58

   * - System
     - Code, 114°E
     - Its numbers against CGCS2000
   * - CGCS2000
     - 4547
     - The same. This is the official system since 2008, and it agrees with a GPS
   * - Xi'an 1980
     - 2383
     - 76 to 119 m too far west, and from 43 m too far south to 9 m too far north
   * - Beijing 1954
     - 2435
     - 29 to 62 m too far north, and from 84 m too far west to 56 m too far east

The two old systems have no exact public parameters. For Beijing 1954, the map is corrected to about 15 m. For Xi'an 1980 no correction is known, so
:func:`~watex.plot_map` warns you, and you give the ``shift``. For exact points, ask the survey office for
control points known in both systems. The ranges come from a `summary of the change to CGCS2000 <https://www.jishulink.com/post/1810475>`__.

.. tip::

   Do not trust the name of the system on a map. A plan marked CGCS2000 can hold numbers in Xi'an 1980. If the lines fall about 100 m too far west,
   this is the usual reason.

The phone maps made in China use another system, GCJ-02, which is moved on purpose by several hundred metres. Do not give their coordinates to WATex, and do not type yours in
them, without a conversion.

.. warning::

   An image looks exact, and it is not. It can be several metres beside its true place, and several years old. Mark the drilling point on the ground, with
   the marks of the survey, and not on the image.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 20 24 56

   * - Option
     - Default
     - When to change it
   * - ``color``
     - none
     - A column of numbers, or of at most eight names
   * - ``label``
     - none
     - A column to write beside each point, such as the name of the village
   * - ``line``
     - ``"line"`` if it exists
     - Another column that names the lines
   * - ``crs``
     - none
     - The code of your coordinates. Only the background needs it
   * - ``background``
     - none
     - ``"satellite"``, or the address of another online map
   * - ``shift``
     - (0, 0)
     - When the lines are beside their true place
   * - ``margin``
     - 0.15
     - 0.5 or more, to see the surroundings of a small site
   * - ``log``
     - no
     - Yes for the resistivity

Another online map
------------------

``background`` accepts the https address of any map that is cut in squares of 256 pixels, with ``{x}``, ``{y}`` and ``{z}`` in it. The owner of the map asks for a text on
the figure, so ``credit`` is then necessary:

.. code-block:: python

   wx.plot_map(
       stations,
       crs=32630,
       background="https://tiles.example.org/{z}/{x}/{y}.png",
       credit="Map: name of the owner",
   )

Privacy and credit
------------------

- **What leaves your computer:** the area of the map and your internet address go to the owner of the map. Your measurements do not. Without ``background``, nothing is sent.
- **Credit:** WATex writes it above the figure. Keep it when you publish.
- **Conditions:** the images belong to their owners. For a report or a paper, read the `conditions of Esri for static maps
  <https://doc.arcgis.com/en/arcgis-online/reference/static-maps.htm>`__ first.

Next: rank the sites before you draw them, with :ref:`guide-exploration`.

.. code-dropdown:: /../scripts/generate_user_guide_site_maps.py
   :language: python
   :title: View the script of the figure on this page
