.. _guide-water-points:

Water supply: Check a list of water points
==========================================

A list of water points comes from several teams, so it has doubles, exchanged places and missing flows.
:class:`~watex.WaterPoints` finds them, then makes the table of villages for the :ref:`forecast and the priority <guide-supply>`.
The points of this page are invented.

Problems of the list
--------------------

French and English words are read, for the names of the columns and for the state of a point:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> villages = pd.DataFrame(
   ...     {
   ...         "site": ["A", "B", "C", "D"],
   ...         "longitude": [-5.2800, -5.3100, -5.2400, -5.3500],
   ...         "latitude": [6.8200, 6.8400, 6.8000, 6.7900],
   ...         "population": [800, 1900, 2600, 900],
   ...         "queue_time": [10, 35, 55, 20],
   ...     }
   ... )
   >>> points = pd.DataFrame(
   ...     [
   ...         ["P1", -5.28012, 6.82041, "fonctionnel", 4.2, 62, 10, 12],
   ...         ["P2", 6.84052, -5.30884, "fonctionnel", 5.0, 55, 8, 8],
   ...         ["P3", -5.31071, 6.84121, "en panne", 1.5, 12, 6, np.nan],
   ...         ["P4", -5.24113, 6.80032, "saisonnier", 2.0, 48, 60, 81],
   ...         ["P5", -5.24114, 6.80032, "fonctionnel", 2.5, 48, 9, 44],
   ...         ["P6", -5.35021, 6.79114, "fonctionnel", np.nan, 60, 11, 5],
   ...         ["P7", -5.23908, 6.80213, "fonctionnel", 3.1, 51, 9, np.nan],
   ...         ["P8", -5.31, 6.84, "fonctionnel", 1.2, 9, 4, 20],
   ...     ],
   ...     columns=[
   ...         "site",
   ...         "longitude",
   ...         "latitude",
   ...         "status",
   ...         "flow",
   ...         "depth",
   ...         "static_level",
   ...         "nitrate",
   ...     ],
   ... )
   >>> model = wx.WaterPoints().fit(points, villages)
   >>> model.issues_[["site", "column", "problem", "level"]]
     site        column                             problem     level
   0   P2     longitude    longitude and latitude exchanged     wrong
   1   P3          flow  flow of a point that does not work  to check
   2   P4  static_level                   deeper than depth  to check
   3   P5          site         same place as another point  to check
   4   P8     longitude                       rounded place  to check

A ``"wrong"`` value is left out. A value ``"to check"`` is kept, because only the field can tell. The column ``advice`` says
what to do. WATex never corrects a value alone, so put P2 right yourself:

.. code-block:: pycon

   >>> points.loc[1, ["longitude", "latitude"]] = [-5.30884, 6.84052]
   >>> model = wx.WaterPoints().fit(points, villages)
   >>> model.status_.tolist()[:3]
   ['no problem found', 'no problem found', 'to check']
   >>> ax = model.plot()

.. figure:: /images/user_guide/water_points_map.png
   :alt: Map of eight water points in four villages, with their state and a red ring around one of them.
   :align: center
   :width: 85%

   The red ring is water above a limit for health. ``plot("problems")`` counts the problems of a long list.

For another language, ``words`` translates the state and the type of a point:

.. code-block:: pycon

   >>> words = {"funcional": "functional", "averiado": "non_functional"}
   >>> spanish = wx.WaterPoints(words=words)

Table of the villages
---------------------

Each point goes to the village that it names in a column ``village``, or else to the nearest one within ``reach``, 1000 m:

.. code-block:: pycon

   >>> table = model.villages_
   >>> names = ["site", "points", "points_in_use", "flow", "dry_season"]
   >>> table[names].round(2)
     site  points  points_in_use  flow  dry_season
   0    A       1              1   4.2        1.00
   1    B       3              2   6.2        1.00
   2    C       3              3   7.6        0.74
   3    D       1              1   NaN         NaN
   >>> supply = wx.SupplyForecast(growth=3).fit(table)
   >>> supply.risk_.tolist()
   ['enough', 'watch', 'deficit now', 'not enough data']

The point P6 of village D works, but nobody measured its flow. So the flow of the village stays empty, and is not zero.
``usual_flow`` gives a flow to the points of one type, when you know a usual one:

.. code-block:: pycon

   >>> usual = wx.WaterPoints(usual_flow={"hand_dug_well": 0.5})

Alerts on the water quality
---------------------------

.. code-block:: pycon

   >>> names = ["site", "village", "substance", "ratio", "alert"]
   >>> model.alerts_[names]
     site village substance  ratio            alert
   0   P4       C   nitrate   1.62  above the limit
   1   P5       C   nitrate   0.88   near the limit
   >>> model.not_analyzed_
   ['P7']

``ratio`` is the value divided by the limit of the World Health Organization, or by yours with ``limits``. Give the results of
the laboratory in another table with ``fit(points, villages, analyses)``. With several dates, the worst value of the last year counts,
because the water changes with the season.

A point without an analysis is never said to be good, and an analysis says nothing about the substances that nobody measured.

What is still missing
---------------------

.. code-block:: pycon

   >>> model.completeness_[["place", "flow", "observed"]].round(2)
   place       1.00
   flow        0.88
   observed    0.00
   Name: known, dtype: float64

Here nobody wrote the date of the visit, ``observed``. After three years, a visit is marked as old.

List for WATER4ALL-Africa
-------------------------

``data_`` has the names and the words that the platform wants:

.. code-block:: pycon

   >>> file = wx.write_water4all(model.data_, country="CI")
   >>> file[["external_id", "operational_status"]].iloc[2].tolist()
   ['P3', 'non_functional']

See :ref:`guide-water4all`.

Rules of the control
--------------------

.. list-table::
   :header-rows: 1
   :widths: 40 16 44

   * - Problem
     - Level
     - Rule
   * - Name used twice
     - wrong
     - Only the first row stays
   * - Impossible value, unknown word, unclear date
     - wrong
     - The limits of WATER4ALL-Africa. A date begins with the year
   * - Longitude and latitude exchanged
     - wrong
     - The place is in the area only after the exchange
   * - Far from the area
     - to check
     - Outside ``area``, or more than 50 km and 5 times the usual distance
   * - Same place as another point
     - to check
     - Closer than ``near``, 10 m
   * - Rounded place
     - to check
     - Two decimals or fewer
   * - Depths in a wrong order
     - to check
     - Such as a water level under the bottom
   * - Very different from the other points
     - to check
     - 10 times the middle value or more, from eight points. It is often a wrong unit
   * - Old visit
     - to check
     - More than ``old_after``, 3 years

The rules for rounded places, old visits and different values are choices of WATex.

Limits of the table
-------------------

- ``distance`` is a straight line, so people walk more.
- A person can use a point of another village. Name the village in the table when you know it.
- A partly working point gives half of its flow. Change it with ``partial``.

.. code-dropdown:: /../scripts/generate_user_guide_water_points.py
   :language: python
   :title: View the script of the figures on this page
