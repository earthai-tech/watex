.. _cli-rank:

watex rank
==========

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

The files
---------

- **Known sites:** one row for each borehole, with its parameters, its ``flow``, and its ``easting`` and
  ``northing``. :ref:`cli-erp` and :ref:`cli-ves` give the parameters.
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

Options
-------

.. cli-options:: rank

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
