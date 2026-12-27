.. _app-quarry:

Quarry
======

SBC estimates the rock of a quarry from several ERT lines, the boreholes and the permit. The volume is a **range**, never one number. It
also says **where to drill next**, with coordinates, even if there is no borehole yet.

.. figure:: /images/app/quarry_window.png
   :alt: SBC with the map of a quarry, its settings, and the table of the volumes.
   :align: center
   :width: 100%
   :figclass: wx-window

   The simulated quarry of the examples. The red places are the next boreholes, in their order.

This is for **hard rock under soft ground**, such as granite or gneiss under its weathered part. Laterite, sand and gravel need
another method.

Steps
-----

#. Open the lines and press **Invert all** (F6). Two lines are the least. Four are better, and some of them should cross.
#. Press **Quarry**. Read the places of the lines, with their elevations.
#. Press **Read the permit**: a table of its corners, or a file of the GPS.
#. Press **Read boreholes** if you have some, and choose the good rock by its name.
#. Press **Estimate the quarry** (F5).
#. Change the floor, the slope or the distance to the border. The figure and the volumes follow at once.

``File > Examples > Simulated quarry`` has all of this, to try it now.

What you prepare
----------------

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - File
     - Columns
     - Needed
   * - Places of the lines
     - ``line``, ``easting``, ``northing``, and ``elevation``
     - Yes
   * - Boreholes
     - ``name``, ``easting``, ``northing``, ``top``, ``bottom``, ``rock``. One row for each layer
     - No, but the range is very wide without them
   * - Permit
     - ``easting``, ``northing``. One row for each corner, in the order around it
     - No. Without it, the quarry is where the lines see the ground
   * - Zones to avoid
     - ``zone``, ``easting``, ``northing``
     - No. For houses, roads or rivers, where nobody can drill

All the files use the same coordinates in metres, such as UTM.

Read the volumes
----------------

The tab **Interpretation** gives three lines. In the example:

- 95 chances in 100 to have **at least 44,000 m³**. This is the careful value, for a loan or a first machine;
- the middle, 50,000 m³;
- 5 chances in 100 to have at least 55,000 m³. Do not promise this one.

With a density you get tonnes, and with the rock taken each year, the years of work. The true volume of this simulated quarry is 47,000 m³.
With only the first three of its boreholes, the range began at 48,000 m³ and missed it by a little: a range of 90% is wrong
one time in ten.

Where to drill next
-------------------

SBC draws 400 rocks that agree with the lines and the boreholes. The best place for the next borehole is where the depth of the rock says
most about the volume. SBC then takes away what this borehole would teach, and looks for the next place. The table gives the
coordinates, the length, the depth where the rock should begin, and the range after each borehole. The method is in :ref:`theory-quarry`.

.. figure:: /images/app/quarry_range.png
   :alt: Range of the volume against the number of boreholes, which becomes smaller.
   :align: center
   :width: 90%

   What the boreholes bring. In blue those that are drilled, in gray what the next ones should bring.

This graph also says when to stop: when the gray part is almost flat, another borehole costs more than it teaches.

.. important::

   The places to drill do not count the houses, the roads or the owners of the ground. Give the zones to avoid, then check each place on
   the field before the machine comes.

The rock and the pit in 3D
--------------------------

.. figure:: /images/app/quarry_3d.png
   :alt: The rock under the ground, then the pit with its walls, in 3D.
   :align: center
   :width: 90%

   *The rock in 3D*, then *The pit in 3D*. Drag to turn them. **Rock to draw** shows the rock of a small or a large volume.

.. _app-quarry-around:

Houses around, and blasts
-------------------------

The figure *Blast: houses and roads around* compares the permit with the houses, roads and water around it:

.. figure:: /images/app/quarry_around.png
   :alt: SBC with a permit, the line at 500 m around it, houses in red and green, and the table of the distances.
   :align: center
   :width: 100%
   :figclass: wx-window

   An invented permit near Tiassalé, Côte d'Ivoire. Red is too close, orange needs a measurement on the field, green is far enough.

#. Read the permit, and choose the rules of your country. The numbers can be changed, for another country or a company.
#. Write the EPSG code of your coordinates, such as 32630 for UTM zone 30 north.
#. Press **Read the houses around** (F5). It needs the internet, and about one minute the first time. Your corners stay on the computer.
#. ``File > Export results`` writes the places in a ``.gpx`` file. Open it in Google Earth to compare them with the image, or on a phone to
   go there.
#. Export them again as ``.csv``, and write *yes* or *no* in the column ``present``.
#. Add a row with ``kind``, ``easting`` and ``northing`` for a place that the map does not have, such as a ``building``, a ``well`` or a
   ``sacred place``. Then press **Read the visit**.

.. warning::

   **The free map misses houses.** In three villages compared with a satellite image, many houses were missing in two of them. Compare
   the places with an image, then go to the field before a blast.

The tab **Interpretation** gives the highest charge for each house, for the vibration. *Blast: charge against the distance* has it for any
distance. Without a recorded blast, SBC uses the standard with a wide doubt. **Read recorded blasts** takes a table with ``distance`` (m),
``charge`` that explodes at the same time (kg) and ``speed`` of the ground (mm/s), and makes the doubt smaller. The method and its tests are
in :ref:`guide-blasting`.

These distances do not count the rocks that fly, which can kill much farther. The next figure does.

.. _app-quarry-shift:

Correct the free map with your GPS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The roads and houses of a free map can be some metres from their real place. Measure three crossings of roads or more with your GPS, four
if you can, and write a table with ``easting`` and ``northing``. **Read marks of the GPS** then finds them on the map, and moves the roads
and the houses of the same source.

The figure *Map: its shift from the GPS* shows the shift and the marks to measure again. When two shifts are possible, SBC says so and
does not move the map. For marks that you read on an image, add ``map_easting`` and ``map_northing``: SBC then shows the shift of this
image, and leaves the free map where it is. The method and its tests are in :ref:`guide-blasting-shift`.

.. _app-quarry-zones:

Zones to empty before a blast
-----------------------------

The figure *Blast: zones to empty* says how far to take away the people and the machines. It counts the rocks that fly, the vibration
and the air:

.. figure:: /images/app/quarry_zones.png
   :alt: SBC with a small blast in a quarry, the zone of the machines at 150 m, the zone of the people at 500 m, and a road to close.
   :align: center
   :width: 100%
   :figclass: wx-window

   The simulated quarry of the examples. The colors say what to do before the blast: the road in orange must be closed.

#. Write the plan of the holes: diameter, burden, stemming, and the charge that fires at the same time.
#. Write the **Distance of the people** of your national regulation. SBC does not have it. Without it, SBC takes 500 m and says that this
   is not the law of your country. The zone is larger when the holes can throw a rock farther, and never smaller.
#. Press **Read the corners** if you fire only a part of the permit. The zones start from this part.
#. The tab **Interpretation** lists the houses to empty and the roads to close.
#. ``File > Export results`` writes the **Report to sign**: one page (``.html``) to print, check and sign.

*Blast: rocks that fly* gives the chance that the farthest rock passes each distance. Film your blasts and measure the farthest rock:
**Read recorded throws** takes a table with ``diameter`` (mm), ``burden``, ``stemming`` and ``distance`` (m), and corrects this chance for
your quarry. The method and its tests are in :ref:`guide-blasting-zones`. The :ref:`map of the project <app-space>` shows the zones too.

.. warning::

   SBC advises. The person who signs the blast decides, and can only make a zone larger. A cave, a weak layer or a hole with too much
   explosive can throw a rock farther than any formula says.

.. _app-quarry-plant:

Places for the crusher, the stocks and the camp
-----------------------------------------------

The figure *Plant: crusher, stocks, camp and road* proposes where to put the plant, and the way of the trucks to the public road:

.. figure:: /images/app/quarry_plant.png
   :alt: SBC with the relief around a quarry, places for the crusher, the stocks and the camp, the way of the trucks, and their table.
   :align: center
   :width: 100%
   :figclass: wx-window

   The invented permit near Tiassalé. The full squares are the first places.

#. Press **Read the houses around** (F5). It brings the relief of the ground too, and the project keeps both.
#. Write the surfaces that you need, and where the wind comes from. The usual values are in grey.
#. Write the plan of the holes in *Blast: zones to empty*. The crusher and the camp then stay outside of the zones of your blast.
#. The **zones to avoid** of the permit count here too: a field, a sacred forest, or good rock to dig later.
#. The tab **Interpretation** says why each place is good. *Stays good* is the part of the trials where the place is still among the best,
   when the weights and the slopes change.
#. ``File > Export results`` writes the places for Google Earth or a GPS (``.gpx``). The :ref:`map of the project <app-space>` shows them.

.. important::

   These are places **to go and see**. The maps do not know the soil, the owners, the fields and the sacred places, and the free relief can
   be wrong by some metres. The method and its tests are in :ref:`guide-blasting-plant`.

Settings
--------

.. sbc-settings:: Quarry

.. sbc-settings:: Houses around, and blasts

.. sbc-settings:: Zones to empty before a blast

.. sbc-settings:: Places for the plant

After the boreholes
-------------------

Add them to the table, press **Read boreholes** and estimate again. If a borehole finds the rock far from what the lines said, look at the
column *From the lines alone*, and check the coordinates and the inversion of the nearest line first.

``File > Export results`` writes the places to drill (``.csv``), or the volumes, the places, the notes and all the settings in one
Excel file.

What SBC does not do
--------------------

- It does not see a bad layer inside of the rock. Only cores show it. Write its part in **Rock that can not be sold**.
- In rough and fractured rock the range can be too narrow: :ref:`guide-quarry` has the tests, on 120 simulated quarries.
- No real quarry has been compared yet.
- It gives an estimated volume, not a reserve. A qualified person signs that one, and an engineer designs the walls.
