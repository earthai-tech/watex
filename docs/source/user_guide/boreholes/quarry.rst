.. _guide-borehole-quarry:

Cores of a quarry
=================

Before a quarry opens, a few boreholes are cored to see if the rock is good enough for crushed stone. This is geotechnical coring, *carottage géotechnique* in French. The driller brings
the rock up in runs of 1.5 m or 3 m, and the geologist writes how much came back, how broken it is, and how strong. The name of the rock is not enough: a granite can be broken over its first metres.

.. figure:: /images/user_guide/borehole_log_quarry.png
   :alt: Log of a cored borehole with its rock, recovery, RQD, fractures, strength and Los Angeles value
   :width: 100%

   The granite begins at 3 m, and the good granite only at 9 m. A crushed zone comes back from 15 to 18 m.

The files are invented: six cored boreholes in a granite, in :download:`quarry_collars.csv <data/quarry_collars.csv>`, :download:`quarry_core.csv <data/quarry_core.csv>`,
:download:`quarry_point_load.csv <data/quarry_point_load.csv>` and :download:`quarry_tests.csv <data/quarry_tests.csv>`. The recovery and the RQD are in metres, as in many field sheets.

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> holes = wx.Boreholes(
   ...     {
   ...         "core": "quarry_core.csv",
   ...         "load": "quarry_point_load.csv",
   ...         "tests": "quarry_tests.csv",
   ...     },
   ...     collars="quarry_collars.csv",
   ... )
   >>> holes
   Boreholes(6 boreholes, 144 m, tables: core, load, tests)
   >>> len(holes.check())
   0

:meth:`~watex.Boreholes.check` also says where the RQD is more than the recovery, which can not be.

.. _guide-core-runs:

Each run of core
----------------

:meth:`~watex.Boreholes.describe_core` puts the measurements of each run together:

.. code-block:: pycon

   >>> runs = holes.describe_core(
   ...     "recovery",
   ...     "RQD",
   ...     fractures="fractures",
   ...     point_load="Is50",
   ...     unit="m",
   ... )
   >>> one = runs[runs["hole"] == "SC2"].iloc[2:8]
   >>> one[["from", "to", "recovery", "rqd", "fractures_per_m", "strength"]].round(1)
       from    to  recovery   rqd  fractures_per_m  strength
   18   3.0   4.5      60.7   0.0              NaN       NaN
   19   4.5   6.0      87.3   9.3             16.7      55.6
   20   6.0   7.5      82.0  12.7             12.0      53.4
   21   7.5   9.0      82.0  11.3             16.0      75.4
   22   9.0  10.5      92.7  75.3              1.3     169.6
   23  10.5  12.0      96.0  79.3              4.7     131.5

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Column
     - What it says
   * - ``recovery``
     - The core that came back, in percent of the run. What is lost is often soil, clay or crushed rock
   * - ``rqd``
     - The core in pieces of 10 cm or more, in percent of the run. Under 25 the rock is very poor, over 75 it is good
   * - ``fractures_per_m``
     - Natural fractures for each metre. Do not count those that the drilling made
   * - ``strength``
     - Compressive strength (MPa). Here it comes from the point load test: the index Is50 is multiplied by ``factor``

The ``factor`` is 24 by default, and is usually from 20 to 25. It changes with the rock, so measure the strength of a few samples in a laboratory.

.. _guide-sound-rock:

Where the good rock begins
--------------------------

Give the lowest values of a rock that you accept. :meth:`~watex.Boreholes.find_sound_rock` follows each borehole down to it:

.. code-block:: pycon

   >>> cores = wx.Boreholes(
   ...     {"core": runs, "tests": holes.tables["tests"]}, holes.collars
   ... )
   >>> sound = cores.find_sound_rock({"rqd": 25, "recovery": 75, "strength": 50})
   >>> compare = sound[["hole", "top", "sound", "waste"]].round(2)
   >>> compare.assign(granite=cores.find_top("granite")["top"])
     hole  top  sound  waste  granite
   0  SC1  4.5   19.5    0.0      3.0
   1  SC2  9.0   15.0    0.0      4.5
   2  SC3  3.0   21.0    0.0      1.5
   3  SC4  7.5   16.5    0.0      6.0
   4  SC5  9.0   12.0    0.2      3.0
   5  SC6  4.5   19.5    0.0      1.5

In SC5, the granite begins at 3 m and the good one at 9 m. ``waste`` is the part of the rock under the top that is poor: the crushed zone of SC5 is 20 % of it.

A good rock must also make a good stone. The laboratory measures how fast it wears, with the Los Angeles (``LA``) and Micro-Deval (``MDE``) tests. A low value is better, so its limit goes in ``most``:

.. code-block:: pycon

   >>> stone = cores.find_sound_rock(
   ...     {"rqd": 25}, {"LA": 30}, optional="LA"
   ... )
   >>> stone[["hole", "top"]].set_index("hole")["top"].to_dict()
   {'SC1': 4.5, 'SC2': 9.0, 'SC3': 3.0, 'SC4': nan, 'SC5': 9.0, 'SC6': 4.5}

SC4 has a good RQD, but its stone wears too fast, so it has no good rock for this use. ``optional`` keeps the parts where the laboratory made no test.

.. important::

   There is no limit for all the uses. A road, a concrete and a railway ask for different values, and so does each country. Take them from the rules of your project.

.. _guide-cores-to-quarry:

To the volume of the quarry
---------------------------

The table goes as it is to :class:`~watex.QuarryEstimate`, with the lines of the site. The part that can not be sold comes from the cores too:

.. code-block:: python

   low, high = sound["waste"].min(), sound["waste"].max()
   quarry = wx.QuarryEstimate(floor=18, density=(2.6, 2.7), waste=(low, high))
   quarry.fit(block, boreholes=sound)

See :ref:`guide-quarry` for the lines and the block. :meth:`~watex.QuarryEstimate.plan_boreholes` says where to core the next ones.

.. _guide-coring-real:

Test on a real quarry
---------------------

WATex read the cores of a limestone quarry project in the north of Canada: eight boreholes and 73 runs, with the recovery and the RQD in metres. The engineers of the project wrote where
the good rock begins in each one, from the cores in their hands.

- The mean recovery and RQD of each borehole agree with the table of the report. The largest difference is 0.6 % for one RQD, and 0.2 % for the others.
- With the default limit, an RQD of 25, WATex gives the same depth in 3 boreholes. In 4 others, it begins 1.2 to 3.1 m deeper, because the engineers accepted the first broken runs. In the last one, it begins 0.5 m higher.
- With the recovery alone, the rock of one borehole would begin 11 m too high. The core came back complete, but in small pieces. Never use the recovery alone.

The report belongs to its authors, so its tables are not in WATex. The strength and the fractures of this page were tested on invented boreholes only.

The report: Wood Environment & Infrastructure Solutions (2020), *Geotechnical investigation of granular and bedrock sources*, Rev 1, for the Government of the Northwest Territories.
It is in the `public registry of the Mackenzie Valley Land and Water Board <https://mvlwb.com/registry/S21Q-004>`__.

.. _guide-coring-ivory-coast:

Granites of Côte d'Ivoire
-------------------------

Yapo (2024) cored five sites of possible quarries in the Birimian of Côte d'Ivoire, down to 5 or 10 m, and measured the wear of the stone. The thesis compares it with the limits of the
LBTP, the national laboratory of public works (1977): for a road, a Los Angeles of 35 or less, and a Micro-Deval of 10 or less.

.. code-block:: pycon

   >>> table = pd.DataFrame(
   ...     [
   ...         ("Grobiassoumé", 0, 5, 38, None),
   ...         ("Grobiassoumé", 5, 10, 37, None),
   ...         ("Gnipi 2", 0, 5, 21, 6),
   ...         ("Gbamakro", 0, 5, 34, 10),
   ...         ("Gbamakro", 5, 10, 31, 7),
   ...         ("Kobadjan", 0, 5, 34, 11),
   ...         ("Kobadjan", 5, 10, 32, 10),
   ...         ("Linguésso SC1", 0, 5, 24, 7),
   ...         ("Linguésso SC2", 0, 5, 37, 14),
   ...     ],
   ...     columns=["hole", "from", "to", "LA", "MDE"],
   ... )
   >>> road = wx.Boreholes(table).find_sound_rock(
   ...     most={"LA": 35, "MDE": 10}, optional="MDE"
   ... )
   >>> road[["hole", "top", "sound"]]
               hole  top  sound
   0   Grobiassoumé  NaN    0.0
   1        Gnipi 2  0.0    5.0
   2       Gbamakro  0.0   10.0
   3       Kobadjan  5.0    5.0
   4  Linguésso SC1  0.0    5.0
   5  Linguésso SC2  NaN    0.0

- The stone of Gnipi 2, of Gbamakro and of the first core of Linguésso is good for a road from the surface. That of Kobadjan is good from 5 m only, because its Micro-Deval is 11 above.
- The two cores of Linguésso are 50 m apart, and only one is good. One core does not describe a site.
- Grobiassoumé passes only with the limit of the other concretes, a Los Angeles of 40. Its Micro-Deval was not measured, so ``optional`` lets the Los Angeles decide alone.

This agrees with what the thesis says of each site. It has no recovery and no RQD, so it does not test them.

The thesis: Yapo, A. M. (2024), *Caractérisation géophysique et géotechnique de sites potentiels de carrières de roches granitiques dans le Birimien ivoirien, essai de modélisation 3D*,
Université Félix Houphouët-Boigny, Abidjan, tables XI and XXI. It is `open to read on HAL <https://theses.hal.science/tel-04680685>`__.

.. paper:: Deere and Deere (1988)
   :doi: 10.1520/STP48465S

   Deere, D. U., and Deere, D. W. (1988). The rock quality designation (RQD) index in practice. *ASTM STP 984*, 91–101.

.. code-dropdown:: /../scripts/generate_user_guide_boreholes_quarry.py
   :language: python
   :title: View the script that draws the figure of this page
