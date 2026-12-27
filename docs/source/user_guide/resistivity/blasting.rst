.. _guide-blasting:

Blasts near houses
==================

A blast in a quarry shakes the ground, and the houses around it. The speed of the ground says if they are at risk. :class:`~watex.BlastVibration` gives the highest charge
that you can explode at the same time, for each distance, with the rules of your country or your own.

.. figure:: /images/user_guide/blast_charge.png
   :alt: Highest charge against the distance to the nearest house, with a red zone under 500 m.
   :align: center
   :width: 85%

   With the rules of Côte d'Ivoire and eight recorded blasts. The dashed line is the usual calculation: half of such blasts pass the limit.

.. important::

   WATex advises, and the person who signs the blast decides. The charge comes from the **vibration** only. The rocks that fly can kill much farther: look at the :ref:`zones to empty
   <guide-blasting-zones>`, which the blaster and the law can only make larger.

Without a recorded blast
------------------------

WATex begins with the law of the Australian standard AS 2187.2 for average conditions, and a wide doubt:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> law = wx.BlastVibration().fit()
   >>> law.max_charge([200, 400, 600])[["distance", "charge", "charge_middle"]].round(0)
      distance  charge  charge_middle
   0     200.0    25.0          107.0
   1     400.0   102.0          430.0
   2     600.0   229.0          966.0

For a house at 400 m, the middle of the law allows 430 kg, but **one blast in two** then passes 10 mm/s. For 5 blasts in 100, the charge is 102 kg. Change this part with ``chance``.

With recorded blasts
--------------------

Put a seismograph near the houses. Each record has the distance (m), the charge that explodes at the same time (kg), and the highest speed of the ground (mm/s):

.. code-block:: pycon

   >>> blasts = pd.DataFrame(
   ...     {
   ...         "distance": [150, 220, 300, 410, 520, 260, 350, 180],
   ...         "charge": [40, 60, 45, 80, 60, 75, 50, 30],
   ...         "speed": [11.9, 5.6, 3.9, 2.6, 1.3, 7.4, 1.9, 5.2],
   ...     }
   ... )
   >>> law = wx.BlastVibration().fit(blasts)
   >>> law.max_charge([200, 400, 600])[["distance", "charge", "charge_middle"]].round(0)
      distance  charge  charge_middle
   0     200.0    44.0           85.0
   1     400.0   175.0          339.0
   2     600.0   394.0          763.0
   >>> law.fit_log_
   ['8 records only. Thirty are usual for a law that can be trusted.']

These numbers are invented. Here the blasts make the doubt smaller, so the charge can grow. On another site they can make the charge smaller, because the ground shakes more than usual.

.. figure:: /images/user_guide/blast_law.png
   :alt: Speed of the ground against the scaled distance, with the recorded blasts, the law and its interval.
   :align: center
   :width: 85%

   The recorded blasts, the law, and where 90 blasts in 100 should be. The scaled distance is the distance divided by the square root of the charge.

:meth:`~watex.BlastVibration.predict` does the opposite: from a planned charge, it gives the speed and the chance to pass the limit.

.. code-block:: pycon

   >>> law.predict(400, 100)[["speed_low", "speed", "speed_high"]].round(1)
      speed_low  speed  speed_high
   0        2.1    3.7         6.3

The error of the distance, from the GPS or an image, goes in ``distance_error``. It usually counts much less than the rock.

Houses, roads and water around
------------------------------

:func:`~watex.load_places` reads what is around the quarry from free maps, anywhere in the world. :class:`~watex.BlastSurroundings` then gives the distance of each place, compares it with the rules,
and finds the charge for each house and for each part of the quarry. It needs the internet the first time, and ``pip install "watex[maps]"``:

.. code-block:: python

   corners = [(295750, 654150), (296050, 654150), (296070, 654370), (295810, 654410)]
   places = wx.load_places(corners, crs=32630)
   near = wx.BlastSurroundings(rules="cote d'ivoire").fit(corners, places)
   near.plot(background="satellite")
   near.write_gpx("visit.gpx")

.. figure:: /images/user_guide/blast_around.png
   :alt: Satellite image with the quarry, the line at 500 m around it, five buildings in red and green, a river and a power line.
   :align: center
   :width: 85%

   An invented quarry near Tiassalé, Côte d'Ivoire. The red part of the quarry is less than 500 m from a building. A power line crosses its corner.

.. warning::

   **The map misses houses.** In three villages compared with a satellite image, it was nearly complete in one, and many houses were missing in the two others. It rarely has the wells, and not the
   sacred places. Look at the image, then go to the field before a blast.

``status`` counts the error of the GPS and of the map. Near the limit it is ``"not sure"``, and only a measurement on the field can tell. You can also write the places yourself:

.. code-block:: pycon

   >>> quarry = [(0, 0), (200, 0), (200, 150), (0, 150)]
   >>> places = pd.DataFrame(
   ...     {
   ...         "kind": ["building", "building", "road"],
   ...         "easting": [715, 200, 320],
   ...         "northing": [100, 900, 50],
   ...     }
   ... )
   >>> near = wx.BlastSurroundings(rules="cote d'ivoire").fit(quarry, places)
   >>> near.places_[["place", "kind", "distance", "required", "status", "charge"]].round(0)
      place      kind  distance  required      status  charge
   0      3      road     120.0     100.0  far enough     NaN
   1      1  building     515.0     500.0    not sure   169.0
   2      2  building     750.0     500.0  far enough   358.0

:meth:`~watex.BlastSurroundings.to_visit` gives the places to check first, and :meth:`~watex.BlastSurroundings.write_gpx` puts them in a phone or a GPS. After the visit, say what is there, and add what
the map does not have:

.. code-block:: pycon

   >>> visited = pd.DataFrame(
   ...     {
   ...         "place": [1, None],
   ...         "present": ["no", None],
   ...         "kind": [None, "sacred place"],
   ...         "easting": [None, 270],
   ...         "northing": [None, 60],
   ...     }
   ... )
   >>> near = near.fit(quarry, places, visited=visited)
   >>> near.places_[["place", "kind", "distance", "status", "visited"]]
      place          kind  distance      status  visited
   0      4  sacred place      70.0   too close     True
   1      3          road     120.0  far enough    False
   2      2      building     750.0  far enough    False

``open_part_`` is the part of the quarry that is far enough from everything, and ``ground_`` has the charge of each small square. The corners of your quarry stay on your computer: the server only sees which
large part of the world is read. Keep the credit of the maps on what you publish.

.. _guide-blasting-shift:

Compare the map with your GPS
-----------------------------

A satellite image can be some metres from the real place, and so are the roads and houses drawn on it. Go to three marks or more that the map shows, four if you can, and measure them with the GPS.
:class:`~watex.MapShift` finds the shift of the map, its error, and the marks to measure again:

.. code-block:: pycon

   >>> marks = pd.DataFrame(
   ...     {
   ...         "name": ["crossing", "bridge", "school", "church"],
   ...         "easting": [512, 1009, 311, 860],
   ...         "northing": [408, 712, 1006, 180],
   ...         "map_easting": [500, 1000, 300, 800],
   ...         "map_northing": [400, 700, 1000, 180],
   ...     }
   ... )
   >>> shift = wx.MapShift().fit(marks)
   >>> shift.shift_.round(1).tolist(), round(shift.map_error_, 1)
   ([10.7, 8.7], 4.5)
   >>> shift.fit_log_
   ['The map is 14 m from the GPS. Correct it with `correct`.', 'Measure again: church.']

.. figure:: /images/user_guide/blast_shift.png
   :alt: Three marks close to each other near the end of the arrow of the shift, and one red mark far to the east.
   :align: center
   :width: 70%

   Each point is the difference between the GPS and the map. The church does not agree with the others. The circle holds the real shift 95 times in 100.

If your marks are **crossings of roads**, you do not need to read them on the map. WATex looks for the crossings around, and for the one shift that fits them all. When two shifts are possible, it
says so and gives no answer:

.. code-block:: python

   shift = wx.MapShift().fit(gps_points, places)
   places = shift.correct(places)
   near = wx.BlastSurroundings(rules="cote d'ivoire").fit(corners, places)

:meth:`~watex.MapShift.correct` then moves only the places of the same source. The houses that a computer found come from another image, with another shift: keep their usual error, or measure the corners of some
houses.

A mark is refused when :math:`|\Delta_i - \bar\Delta|^2 > s^2 (1 - 1/n) \, \chi^2`, with :math:`\Delta_i` its difference, :math:`\bar\Delta` the shift, :math:`n` the number of marks and :math:`s` the errors of
the GPS and of the mark together. The error of the shift is :math:`s / \sqrt{n}`.

.. _guide-blasting-zones:

Zones to empty before a blast
-----------------------------

:class:`~watex.BlastZones` takes the places around and the plan of the holes. The ``burden`` is the rock in front of a hole, and the ``stemming`` is the closed top of the hole:

.. code-block:: pycon

   >>> near = wx.BlastSurroundings(rules="cote d'ivoire").fit(quarry, places)
   >>> holes = {"diameter": 89, "density": 0.85, "burden": 3, "stemming": 2.5, "charge": 60}
   >>> zones = wx.BlastZones().fit(near, holes)
   >>> zones.zones_[["zone", "distance", "reason"]]
           zone  distance                              reason
   0     people     500.0        usual distance, not your law
   1   machines     150.0       5 blasts in 100 throw farther
   2  vibration     310.0  10 mm/s, passed by 5 blasts in 100
   3        air     940.0   125 dB, passed by 5 blasts in 100
   >>> zones.places_[["place", "kind", "distance", "to_do"]]
      place      kind  distance  to_do
   0      3      road     120.0  close
   1      1  building     515.0  empty
   2      2  building     750.0

The house at 515 m is in the list because of the error of the map: it can be closer than 500 m. Give the corners of the part to fire in ``blast``, and the zones start from it:

.. figure:: /images/user_guide/blast_zones.png
   :alt: Map of a quarry with the part to blast, the zone of the people at 500 m and the zone of the machines at 150 m, and houses outside.
   :align: center
   :width: 85%

   The invented quarry again. The zones are around the blue part, and the colors say what to do before the blast.

**The people** stay outside of the largest of three distances: the one of the rules, four times the throw of a careful formula, and the distance that 1 blast in 100 passes.

**Write the distance of your national regulation** in ``people_distance``. Each country has its own one, and WATex does not have it yet. The zone never becomes smaller than the two other distances:

.. code-block:: pycon

   >>> rules = wx.blast_rules("cote d'ivoire").change(people_distance=600)
   >>> near = wx.BlastSurroundings(rules=rules).fit(quarry, places)
   >>> wx.BlastZones().fit(near, holes).people_
   600.0

Without it, WATex takes 500 m and asks for yours, in the notes and in the report. This is the number of the `Indian safety administration <https://elibrarywcl.wordpress.com/wp-content/uploads/2015/02/dgms-all-circular-2003.pdf>`__,
after a rock that flew 412 m and killed.

**The rocks that fly** follow the formula of A. Moore, who gives it in `this report <https://vpa-web.s3.amazonaws.com/wp-content/uploads/2022/05/Beveridge-North-West-PSP-047.-Evidence-Statement-Adrian-J.-Moore-Terrock.pdf>`__
with the factors 2 for the machines and 4 for the people:

.. math::

   L = \frac{27^2}{9.8} \left( \frac{\sqrt{m}}{\min(B, S)} \right)^{2.6}

:math:`m` is the explosive in one metre of hole (kg/m), :math:`B` the burden and :math:`S` the stemming (m). WATex counts the shorter way out, in all directions. One number is not enough: on some
sites the farthest rock goes to a quarter of :math:`L`, on others to two or three times :math:`L`. So WATex gives the chance for each distance:

.. figure:: /images/user_guide/blast_throw.png
   :alt: Part of the blasts that throw a rock farther than each distance, from 100 in 100 near the blast to less than 1 in 100 at 500 m.
   :align: center
   :width: 85%

   ``zones.plot("throw")``. This is the farthest rock of a blast, not the chance that it hits somebody.

Film your blasts and measure the farthest rock. A table with the holes and this ``distance`` goes in ``throws``. It can make a zone larger, but the factors 2 and 4 stay: the blasts that go
well do not tell what a bad hole does.

**The air** comes from the usual range of the standard AS 2187.2, where the highest constant is ten times the lowest. Measure it near the houses.

The report is one page to open in a browser, to print and to sign. It has the zones, the places to empty, the holes, the rules with their sources, and what is not known:

.. code-block:: python

   zones.write_report("blast_12.html", title="My quarry, blast 12", author="Awa", reviewer="")

Without a ``reviewer``, it says that no blaster has checked it.

.. _guide-blasting-plant:

Places for the crusher, the stocks and the camp
-----------------------------------------------

:class:`~watex.PlantSites` takes the places around, or the zones of a blast, and the elevation of the ground. :func:`~watex.load_relief` reads it from a free map. Your own survey is better: give a table
with ``easting``, ``northing`` and ``elevation``.

.. code-block:: python

   relief = wx.load_relief(corners, crs=32630)
   plant = wx.PlantSites(wind_from=225).fit(near, relief)
   plant.sites_
   plant.plot(background="satellite")
   plant.write_gpx("plant.gpx")

.. figure:: /images/user_guide/blast_plant.png
   :alt: Map of the relief with the quarry, three places for the crusher, the stocks and the camp, and the way of the trucks to the road.
   :align: center
   :width: 85%

   The invented quarry near Tiassalé. The full squares are the first places, and the dashed line is the way of the trucks. The way stays away from the river, because a bridge costs much.

WATex works in three steps:

1. **It takes away what is forbidden.** The distances to the quarry, the houses, the roads and the water count the errors of the map. The steep ground, the valleys and your own zones in ``avoid``
   go out too. ``land`` keeps the plant in your permit.
2. **It compares what stays.** The reasons are the way of the trucks, the public road, the slope, and the dust that goes to the houses or to the camp.
3. **It changes the weights and the slopes 200 times.** ``chance`` is the part of the draws where a place is allowed and among the best 5 % of the ground. A place with a small ``chance`` depends on your weights.

The usual values are choices, not rules. Write those of your company in ``needs`` and ``weights``:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * -
     - Crusher
     - Stocks
     - Camp
   * - Surface
     - 1 ha
     - 2 ha
     - 0.5 ha
   * - Highest slope
     - 10 %
     - 8 %
     - 12 %
   * - From the houses
     - 500 m
     - 500 m
     - No limit
   * - From the quarry
     - Zone of the machines
     - Zone of the machines
     - Zone of the people

The 500 m come from the `separation distances of Victoria, Australia <https://www.epa.vic.gov.au/sites/default/files/2025-08/Separation-distance-guideline_minor-updates2025-04-07.docx>`__, for a quarry that
crushes. Your country can ask for another number. The road accepts slopes to 10 %, which ``max_grade`` changes.

.. important::

   These are places **to go and see**. The soil, the owners, the fields and the sacred places are not on the maps. The free relief is often wrong by some metres, so it is not enough to build.

Rules of your country
---------------------

.. list-table::
   :header-rows: 1
   :widths: 34 22 44

   * - Rule
     - ``"france"``
     - ``"cote d'ivoire"``
   * - Speed at a house
     - 10 mm/s, corrected with the frequency
     - The French one: no Ivorian limit was found
   * - Air
     - 125 dB
     - The French one
   * - No blast closer to a house than
     - Not in these texts
     - 500 m: practice of the profession, not found in a published text
   * - People before a blast
     - Not given: write yours. 500 m is used until then
     - The same
   * - Roads, wells, sacred places
     - Not in these texts
     - 100 m without an agreement: mining code of 2014, article 113

Each rule keeps its ``sources``. The law can change, so ask the administration. For another country, a company or old houses, write your own rules:

.. code-block:: pycon

   >>> rules = wx.blast_rules("cote d'ivoire").change(
   ...     name="My quarry", house_distance=300, speed=5
   ... )
   >>> law = wx.BlastVibration(rules).fit(blasts)
   >>> law.max_charge([250, 400])[["distance", "allowed", "charge"]].round(0)
      distance  allowed  charge
   0     250.0    False     0.0
   1     400.0     True    76.0
   >>> wx.BlastRules(name="My country", speed=8, house_distance=250).speed
   8

``weights`` corrects the speed with the frequency. A slow ground, under 5 Hz, is worse for a house. Give the ``frequency`` of your records to use it.

How it learns
-------------

.. math::

   \ln V = \ln K - B \ln \frac{R}{\sqrt{Q}} + e

:math:`V` is the speed (mm/s), :math:`R` the distance (m) and :math:`Q` the charge (kg). The usual :math:`K = 1140` and :math:`B = 1.6` count as a first knowledge, with a doubt. The recorded blasts correct
them by the rule of Bayes. So three blasts already help, and with many of them the usual law no longer counts. The charge comes from the high end of the next blast, which holds the doubt
on the law and the difference from one blast to another.

Tests
-----

**On published blasts.** Part of the blasts of four sites that are under the high end, for 95 asked in 100. WATex learned on some blasts of the site, and looked at the others:

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Known blasts
     - 0
     - 3
     - 5
     - 8
   * - `Spain, limestone, 22 blasts <https://core.ac.uk/download/491489489.pdf>`__
     - 100 %
     - 95 %
     - 95 %
     - 96 %
   * - `Egypt, limestone, 18 blasts <https://www.upet.ro/miningrevue/Vol_22_2016/Issue_4/03%20Elbeblawi%20M.pdf>`__
     - 100 %
     - 95 %
     - 94 %
     - 92 %
   * - `Malaysia, hard rock, 10 blasts <https://ajol.info/index.php/fuoyejet/article/view/289981/272861>`__
     - 100 %
     - 100 %
     - 100 %
     - 100 %
   * - `India, coal and its cover, 14 blasts <https://www.ultraenviro.com/nirm-vib-report.pdf>`__
     - 100 %
     - 90 %
     - 91 %
     - 95 %

The first doubt was chosen with these four sites, so they are not a proof. A smaller one, which seemed good at first, missed a third of the blasts of the Indian site.

**The distances** are the same as those of the library Shapely for 300 simulated quarries with 60 points, lines and areas around each one.

**On 400 simulated sites**, some of them much stronger than usual, with the charge that WATex gives for a house at 400 m and 5 blasts in 100:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Known blasts
     - Usual charge
     - Blasts that pass
     - On the worst sites
   * - 0
     - 102 kg
     - 3 %
     - 23 %
   * - 5
     - 198 kg
     - 4 %
     - 14 %
   * - 10
     - 187 kg
     - 4 %
     - 13 %
   * - 30
     - 206 kg
     - 4 %
     - 10 %

Without a record, a site that shakes much more than usual is not protected enough. So make the first blasts smaller, and record them.

**The shift of a map.** On 166 real crossings around Tiassalé, WATex moved the map by a known shift of about 10 m in each direction, and added the errors of a GPS. Each row has 800 tests:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Marks
     - WATex answers
     - Usual error of the shift
     - Wrong mark found
   * - 4, read on the map
     - 100 %
     - 4 m
     -
   * - 4, one is wrong by 50 m
     - 97 %
     - 4 m
     - 100 %
   * - 4 crossings, found by WATex
     - 94 %
     - 3 m
     -
   * - 4 crossings, one is wrong by 50 m
     - 68 %
     - 4 m
     - 94 %
   * - 6 crossings, one is wrong by 50 m
     - 99 %
     - 3 m
     - 95 %

No shift was wrong by more than 15 m, and the circle held the real one 92 to 96 times in 100. When WATex does not answer, measure more marks.

**The places of the plant.** For 24 invented quarries in the south of Côte d'Ivoire, the slopes were read again on another free relief, Copernicus GLO-30, which WATex did not use. All the 72 places for the crusher
were under 10 % there too, against 93 % of the ground that the first relief allows. No engineer has checked a proposed place on the field yet.

**The rocks that fly.** These zones are without the 500 m of the rules, with the density of a light explosive, which gives the smallest zones:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Measured on
     - Farthest rock
     - Machines
     - People
   * - `Iran, copper mine, 18 blasts <https://jme.shahroodut.ac.ir/article_2405_e6a64c6015adfee322ccf9a1101577d1.pdf>`__
     - 19 to 85 m
     - 18 blasts inside
     - 18 blasts inside
   * - `Indonesia, limestone, 30 blasts <https://jrti.eloracenter.org/jrti/article/download/6988/3297/23200>`__
     - 211 m
     - 170 m
     - 330 m
   * - `Indonesia, sandstone, 60 blasts <https://doi.org/10.1515/geo-2022-0624>`__
     - 133 m
     - 460 m
     - 920 m
   * - `Accident, Illinois, 1989 <https://stacks.cdc.gov/view/cdc/9427/cdc_9427_DS1.pdf>`__
     - 320 m
     - 230 m
     - 460 m
   * - `Accident, India, 2017 <https://link.springer.com/article/10.1007/s40033-020-00215-4>`__
     - 280 m
     - 290 m
     - 580 m

The victims of five other American accidents, at 69 to 283 m, were also inside the zone of the people. The first doubt was chosen with the three sites, so they are not a proof. The accidents were not
used. For the two Indonesian sites, only the mean of the holes is published. The papers rarely give each blast: send yours if you can.

.. code-dropdown:: /../scripts/check_blast_zones.py
   :language: python
   :title: View the script of the tests of the rocks that fly

.. code-dropdown:: /../scripts/check_map_shift.py
   :language: python
   :title: View the script of the tests of the shift

.. code-dropdown:: /../scripts/check_plant_sites.py
   :language: python
   :title: View the script of the tests of the plant

.. code-dropdown:: /../scripts/check_blast_law.py
   :language: python
   :title: View the script of these tests
