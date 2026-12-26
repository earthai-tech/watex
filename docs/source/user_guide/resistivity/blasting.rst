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

   WATex advises, and the person who signs the blast decides. This page is about the **vibration** only. The rocks that fly can kill much farther: their zone comes from the blaster and the law,
   and this result must never make it smaller.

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
   :alt: Satellite image with the quarry, the line at 500 m around it, four buildings in red and orange, a river and a power line.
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

.. code-dropdown:: /../scripts/check_blast_law.py
   :language: python
   :title: View the script of these tests
