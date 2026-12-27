.. _app-space:

Map of the project
==================

Where is your work on the Earth? **Map**, in the toolbar, opens one tab for the whole project. SBC flies from space to your
lines, as Google Earth does, and you see them over a satellite image, the streets or the relief.

.. figure:: /images/app/map_of_a_site.png
   :alt: Four lines, four boreholes and a permit on the map of SBC, with the list of the layers and the arrow of the north.
   :align: center
   :width: 100%
   :figclass: wx-window

   The example *Simulated quarry on the map*. It is close to the ground, so the image is pale and the grid helps.

.. _app-coordinates:

Give the coordinates
--------------------

``Data > Coordinates`` has the places of all the items, in one coordinate system.

.. figure:: /images/app/coordinates_window.png
   :alt: The coordinate system of the project, and the easting and northing of the points of each line.
   :align: center
   :width: 60%
   :figclass: wx-window

   One row for each point. The text under the table tells what is missing, or what looks wrong.

1. Write the **coordinate system**: the UTM zone with N or S, such as ``30N``, or an EPSG code, such as ``32630``. Your GPS shows
   the zone beside the coordinates.
2. Press **Read a file or a GPS**, paste two columns, or write the numbers.
3. Press **OK**.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Item
     - Its points
   * - Sounding
     - One point, at its center
   * - Profile, line of electrodes
     - The first and the last one, in the order of the distances. Add points between them if the line turns
   * - Line already placed in 3D
     - Nothing: SBC takes those of :ref:`the view in 3D <app-fence>`
   * - Profile or map whose table has coordinates
     - Nothing more than the coordinate system

SBC reads ``.gpx``, the text of Garmin, and tables with an easting and a northing, or a longitude and a latitude. The name of each
point starts with the name of its item: ``L1 start`` and ``L1 end`` belong to the line ``L1``.

If the numbers look like degrees or like distances from a place of your own, or if the easting and the northing are swapped, SBC
says so and leaves the item out of the map.

Look at the map
---------------

.. figure:: /images/app/map_satellite.png
   :alt: The satellite image around the site, with the roads and the names of the villages.
   :align: center
   :width: 100%
   :figclass: wx-window

   The satellite image with *Roads and names*, a little farther from the same place.

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - To
     - Do this
   * - Move, turn or lean the map
     - Pull it with the left button, then with the right one
   * - Put the north up again, and see from above
     - Click the arrow of the north. It always turns with the map
   * - Go to one item
     - ``Show on the map``, in the menu View or with the right button in the project
   * - Know what an item is, and open it
     - Click it on the map
   * - See the hills
     - Tick *Ground in 3D*

.. list-table::
   :header-rows: 1
   :widths: 26 37 37

   * - Background
     - Good for
     - Take care
   * - Satellite
     - The forest, the fields and the towns around
     - One pixel is 10 m, and the image is of 2016
   * - Streets and buildings
     - The access, the villages, the rivers
     - Many houses can be missing in a village
   * - Relief
     - The hills and the valleys
     - Too rough for the :ref:`topography <app-topography>` of a line
   * - Plain
     - A computer that never had the internet
     - Only the countries, and your work

**A sharp satellite image** comes from Esri, with your own key. Make a free account on
`ArcGIS Location Platform <https://location.arcgis.com>`__, create an API key that can use the basemaps, and write it in the
settings of the map. The key stays on your computer.

.. _app-space-ground:

See what the lines found
------------------------

.. figure:: /images/app/map_ground.png
   :alt: The resistivity at 10 m of depth between four lines, the places to drill, and the section of a line under the map.
   :align: center
   :width: 100%
   :figclass: wx-window

   The ground at a depth of 10 m, and the section of the line Q2. The pink point is the same place on both.

1. Put two lines or more in one :ref:`view in 3D <app-fence>`, with their true places, and invert them.
2. Press **Map**. The ground lies at its place, with the colors of RES2DINV.
3. Move the slider **Depth** to go down.
4. Click a line. Its section opens under the map. Move the mouse on the section, or on the line, and a point shows the same place on
   the other one.

A click on a profile or a sounding opens its curve in the same way.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - On the map
     - When
   * - Resistivity, chargeability or phase at each depth
     - Two lines of a view in 3D are inverted. After ``Invert in 3D``, the map uses that inversion
   * - Top of the good rock
     - The :ref:`quarry <app-quarry>` is estimated. Choose it in *Map of the ground*
   * - Places to drill
     - A quarry or an :ref:`ore <app-ore-grade>` is estimated, the bodies of a view in 3D are found, or the station of a profile is found. Click one to read its length
   * - Houses, roads, water
     - They were read :ref:`around the permit <app-quarry-around>`. Red is too close, orange is not sure, green is far enough
   * - Zones of a blast
     - The figure *Blast: zones to empty* was opened. Orange is the :ref:`zone of the machines <app-quarry-zones>`, red the zone of the people

.. warning::

   Between two lines, nobody measured the ground. SBC estimates it, and says how far it is usually wrong: under the colors, or in a
   small window when the mouse stays on them. Look at the lines first, and put a borehole near one of them.

A picture for a report
----------------------

Write a title in the list on the left, then press **Save the picture**. It has the north, the legend, the depth and the colors of the
ground, the coordinate system and the sources of the map, which their licenses ask you to keep. The scale is there only when you see the map from above, because in a
leaning view the distances are not the same everywhere.

.. _app-space-field:

In the field, without the internet
----------------------------------

1. Before you leave, look at your site on the map.
2. Press **Keep this area**, in the list on the left. The satellite image, the streets and the relief come on the computer, for what
   you see and at least 5 km around the middle. It takes some seconds and about 10 MB.
3. Try it: take away the tick of *Maps of the internet* in the settings, and look at the map.

The areas are in the list with their size. Click one to go there, or the cross to remove it. The images of Esri can not stay on the
computer: their terms ask for the internet each time.

Measure a distance or an area
-----------------------------

Press **Measure** and click the points. SBC writes the distance along them, and the area when there are three points or more. Pull a
point to move it.

Place a line without a GPS
--------------------------

.. figure:: /images/app/map_place.png
   :alt: The line Q2 drawn between two points of the map, with its length and the button to save the place.
   :align: center
   :width: 100%
   :figclass: wx-window

   The start of the line was clicked, then a point in its direction. The line ends where its tape ends.

1. Press **Place...** and choose the line, the profile or the sounding.
2. Click the start of the distances, then the end. For a line that turns, click each corner. A sounding has one point.
3. Press **Save the place**, then save the project. When the item has coordinates already, the button is **Move it here**, and it
   asks once more before it replaces them.

A straight line keeps the length of its tape. Take the tick away to end it where you click.

.. warning::

   On the free image, a point can be 20 m wrong. It is enough to show where the work was, and not enough to drill or to join lines
   in 3D. Use the coordinates of a GPS for that.

.. _app-space-share:

Share the map
-------------

Press **Save for Google Earth or a GPS** in the settings of the map, or **File > Export**, and choose the kind of file.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - File
     - What it has
   * - ``.kmz``
     - For Google Earth: everything that has a place, the section of each inverted line when you click it, and the ground at each depth
       with its colors. The list of Google Earth shows one depth at a time.
   * - ``.gpx``
     - For a GPS: the places to drill, the boreholes, the soundings, the two ends of each line, and the lines to follow. The points of a
       map of the field and the houses are not in it.
   * - ``.geojson``
     - For QGIS and other map programs: the shapes, with the name of their layer. The ground at each depth is not in it.

The coordinates are longitudes and latitudes (WGS 84). The file says where the site is, so choose who gets it.

Your data stay on your computer
-------------------------------

SBC never sends your lines, your results or their names. The servers of the maps see only which part of the Earth you look at. To
ask nothing at all to the internet, take away the tick of *Maps of the internet* in the settings of the map.

.. note::

   On Linux, the map opens in your browser. It stays connected to SBC: a click on *Open in SBC* opens the item there.
