.. _cli-rank:

watex rank: order of drilling
=============================

.. rst-class:: wx-app-lead

Rank the places of a campaign before you drill, from the boreholes that you already have.

First run
---------

.. code-block:: console

   $ watex example bagoue known.csv --part known
   Written: known.csv
   $ watex example bagoue new.csv --part new
   Written: new.csv
   $ watex rank known.csv --candidates new.csv --features power --features magnitude --features geology --random-state 0 --figure ranking.png
   Groundwater exploration
     n_boreholes     411
     score           0.8776
     real_coverage   0.8978
     interval_width  1.965
     (note: Column 'borehole' was read as 'site'. The model was tested in areas
      of 16.1 km.)

         rank  chance  flow  low  high caution   easting   northing
   site
   b382     1    0.98  4.53 2.20  6.86         776305.00 1151489.00
   b349     2    0.97  3.83 1.79  5.87         774778.00 1080195.00
   b391     3    0.89  2.48 1.00  3.97         745042.00 1072234.00
   b297     4    0.89  2.45 0.98  3.92         775487.00 1054834.00
   b217     5    0.87  2.30 0.89  3.70         777166.00 1046337.00
   b233     6    0.84  2.14 0.80  3.49         775217.00 1055757.00
   b235     7    0.66  1.55 0.45  2.65         777048.00 1053922.00
   b99      8    0.61  1.43 0.38  2.48         790594.00 1092865.00
   b328     9    0.57  1.36 0.34  2.37         740699.00 1104707.00
   b243    10    0.44  1.15 0.22  2.08         762364.00 1058310.00
   b28     11    0.38  1.06 0.17  1.96         790594.00 1092865.00
   b42     12    0.28  0.91 0.08  1.74         790234.00 1093062.00
   b224    13    0.28  0.91 0.08  1.74         770716.00 1066123.00
   b148    14    0.22  0.83 0.03  1.62         749534.00 1061331.00
   b205    15    0.16  0.72 0.00  1.47         759426.00 1048897.00
   b3      16    0.15  0.70 0.00  1.44         774610.00 1136762.00
   b86     17    0.06  0.49 0.00  1.15         779349.00 1035020.00
   b154    18    0.02  0.31 0.00  0.89         778287.00 1095277.00
   b221    19    0.01  0.27 0.00  0.84         759393.00 1053668.00
   b418    20    0.00  0.10 0.00  0.60         743104.00 1039272.00
   Written: ranking.png

The data are those of Bagoue, in Côte d'Ivoire. ``known.csv`` has 411 boreholes with their flow, and
``new.csv`` 20 others without it.

.. figure:: /images/cli/rank_ranking.png
   :alt: Expected flow of twenty places, with their intervals, the best at the top.
   :align: center
   :width: 100%

   The expected flow of each place, with its interval.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``score``
     - Quality of the expected flows (R²), in areas that the model did not see. 1 is perfect, and 0 is no better than the mean flow.
   * - ``real_coverage``
     - Part of the boreholes whose flow was inside their interval. It must be close to ``--coverage``.
   * - ``chance``
     - Chance to have more than ``--minimum-flow``
   * - ``flow``, ``low``, ``high``
     - Expected flow, and its interval
   * - ``caution``
     - A value outside those of the known boreholes

The intervals are wide. They are enough to choose where to drill first, but not to promise a flow.

What the command does
---------------------

1. It joins the parameters of the known boreholes with their flow, and learns the link between them.
2. It tests this link in areas that the model did not see. ``score`` and ``real_coverage`` come from this test, so they say what to
   expect in a new area.
3. It gives each candidate an expected flow, an interval, and the chance to pass ``--minimum-flow``.
4. It sorts the places, and marks those that do not look like the known boreholes.

The files
---------

- **Known sites:** one row for each borehole, with its parameters, its ``flow``, and its ``easting`` and
  ``northing``. :ref:`watex collect <cli-collect>` makes this table.
- **Candidates:** the same columns, without the flow.

When the flows are in another file, give it after the first one. The names of the sites join them:

.. code-block:: bash

   watex rank surveys.csv boreholes.csv --candidates new.csv --table order.csv

The model needs 20 known boreholes or more, and 100 is better. Those of one region say little about
another.

Columns to learn from
---------------------

Repeat ``--features`` for each column. By default, WATex takes all of them, except names, positions
and what is known only after drilling. Leave out a column that was filled in after the drilling,
because it gives the answer away.

The success that you need
-------------------------

``--minimum-flow`` is the flow that makes a borehole useful, in the unit of your data. 1 m³/h is enough for a hand pump, but a small network
needs more. The chances change, and the flows do not:

.. code-block:: console

   $ watex example bagoue new.xlsx --part new
   Written: new.xlsx
   $ watex rank known.csv --candidates new.xlsx --features power --features magnitude --features geology --random-state 0 --minimum-flow 3 --table network.csv
   Groundwater exploration
     n_boreholes     411
     score           0.8776
     real_coverage   0.8978
     interval_width  1.965
     (note: Column 'borehole' was read as 'site'. The model was tested in areas
      of 16.1 km.)

         rank  chance  flow  low  high caution  easting  northing
   site
   b382     1    0.76  4.53 2.20  6.86           776305   1151489
   b349     2    0.61  3.83 1.79  5.87           774778   1080195
   b391     3    0.20  2.48 1.00  3.97           745042   1072234
   b297     4    0.19  2.45 0.98  3.92           775487   1054834
   b217     5    0.15  2.30 0.89  3.70           777166   1046337
   b233     6    0.12  2.14 0.80  3.49           775217   1055757
   b235     7    0.03  1.55 0.45  2.65           777048   1053922
   b99      8    0.02  1.43 0.38  2.48           790594   1092865
   b328     9    0.02  1.36 0.34  2.37           740699   1104707
   b243    10    0.01  1.15 0.22  2.08           762364   1058310
   b28     11    0.01  1.06 0.17  1.96           790594   1092865
   b42     12    0.00  0.91 0.08  1.74           790234   1093062
   b224    13    0.00  0.91 0.08  1.74           770716   1066123
   b148    14    0.00  0.83 0.03  1.62           749534   1061331
   b205    15    0.00  0.72 0.00  1.47           759426   1048897
   b3      16    0.00  0.70 0.00  1.44           774610   1136762
   b86     17    0.00  0.49 0.00  1.15           779349   1035020
   b154    18    0.00  0.31 0.00  0.89           778287   1095277
   b221    19    0.00  0.27 0.00  0.84           759393   1053668
   b418    20    0.00  0.10 0.00  0.60           743104   1039272
   Written: network.csv

Only two places keep more than one chance in two. The order is the same, because it follows the expected flow.

Width of the intervals
----------------------

``--coverage`` is the part of the new boreholes whose flow must be inside the interval. 0.9 is careful. With 0.5, the intervals are
less than half as wide (0.73 against 1.97), but every second borehole falls outside them. Compare ``real_coverage`` with what
you asked: if it is much lower, the known boreholes do not look like the places of the test.

A column that gives the answer
------------------------------

In this table, ``sfi`` is zero for almost all the dry boreholes and for no other. The command sees it:

.. code-block:: console

   $ watex rank known.csv --candidates new.csv --features power --features magnitude --features geology --features sfi --random-state 0 --table doubtful.csv
   watex: warning: 'sfi' is 0 at 57 sites, and the result is 0.0 at 57 of them. If this value was filled in after drilling, the model learns the answer. Correct these sites, or leave out the feature.
   Groundwater exploration
     n_boreholes     411
     score           0.9085
     real_coverage   0.9148
     interval_width  1.391
     (note: Column 'borehole' was read as 'site'. The model was tested in areas
      of 16.1 km. 'sfi' is 0 at 57 sites, and the result is 0.0 at 57 of them. If
      this value was filled in after drilling, the model learns the answer.
      Correct these sites, or leave out the feature.)

         rank  chance  flow  low  high caution   easting   northing
   site
   b382     1    1.00  4.43 2.81  6.05         776305.00 1151489.00
   b349     2    0.99  3.72 2.31  5.13         774778.00 1080195.00
   b391     3    0.98  3.07 1.85  4.29         745042.00 1072234.00
   b217     4    0.94  2.35 1.34  3.37         777166.00 1046337.00
   b297     5    0.76  1.61 0.82  2.41         775487.00 1054834.00
   b233     6    0.74  1.59 0.80  2.38         775217.00 1055757.00
   b99      7    0.65  1.44 0.70  2.19         790594.00 1092865.00
   b243     8    0.60  1.37 0.65  2.10         762364.00 1058310.00
   b328     9    0.41  1.16 0.50  1.82         740699.00 1104707.00
   b3      10    0.34  1.08 0.44  1.71         774610.00 1136762.00
   b235    11    0.32  1.05 0.42  1.68         777048.00 1053922.00
   b42     12    0.31  1.05 0.42  1.68         790234.00 1093062.00
   b205    13    0.31  1.05 0.42  1.68         759426.00 1048897.00
   b148    14    0.18  0.89 0.31  1.48         749534.00 1061331.00
   b28     15    0.16  0.86 0.28  1.43         790594.00 1092865.00
   b221    16    0.05  0.63 0.12  1.13         759393.00 1053668.00
   b86     17    0.02  0.52 0.04  0.99         779349.00 1035020.00
   b224    18    0.00  0.10 0.00  0.46         770716.00 1066123.00
   b154    19    0.00  0.00 0.00  0.33         778287.00 1095277.00
   b418    20    0.00  0.00 0.00  0.32         743104.00 1039272.00
   Written: doubtful.csv

The ``score`` rises from 0.88 to 0.91, but a new place has no such zero, so the gain is not real. Choose the columns with
``--features`` when you see this warning.

Options
-------

.. cli-options:: rank

The same in Python
------------------

.. code-block:: python

   import watex as wx

   study = wx.GroundwaterExploration(
       minimum_flow=1.0,
       features=["power", "magnitude", "geology"],
       random_state=0,
   )
   study.fit("known.csv")
   print(study.summary())
   sites = study.predict("new.csv")
   study.plot(sites)

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``The model explains little of the flow``
     - Do not choose a place with it. Add boreholes, or other parameters.
   * - A place has a ``caution``
     - One of its values is outside those of the known boreholes. Do not trust this place as much as the others.
   * - The order changes at each run
     - Add ``--random-state 0``.

.. seealso::

   :ref:`guide-exploration` explains the study, and :ref:`guide-exploration-budget` how many boreholes to
   drill.
