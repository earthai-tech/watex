.. _cli-jar-tests:

watex jar-tests: best dose of jar tests
=======================================

.. rst-class:: wx-app-lead

Find the smallest dose of coagulant that makes a water clear, in one jar test or in a whole book of them.

First run
---------

``watex example plant`` writes the files of an invented plant: its records, its jar tests and its hand samples.

.. code-block:: console

   $ watex example plant plant
   Written: 3 files in plant
   $ watex jar-tests plant/jar_tests.csv --goal 5 --table doses.csv --figure doses.png
   Jar tests
     (note: 14 tests (9, 19, 29, ...) already reached the goal with the smallest
      dose. Start the next ones lower. 67 tests (3, 6, 7, ...): with too much
      product, the water was cloudy again.)
   test                date  turbidity  ph  conductivity  temperature  alkalinity   status  dose  low  high  clearest  settled  too_much
      1 2026-05-01 08:00:00       19.3 6.9         129.0         26.8        65.0    found  10.5 10.0  13.0      22.0      1.3       NaN
      2 2026-05-03 08:00:00       26.2 6.9         123.0         26.8        61.0    found  11.6 10.0  15.0      26.0      1.2       NaN
      3 2026-05-05 08:00:00       21.1 6.9         128.0         26.8        64.0    found   9.2  6.0  10.0      20.0      1.2      33.0
      4 2026-05-07 08:00:00       20.8 6.9         121.0         26.8        60.0    found   9.7  7.0  10.0      22.0      1.0       NaN
      5 2026-05-07 14:00:00       59.0 7.0         117.0         27.6        57.0    found  16.1 14.0  20.0      34.0      1.0       NaN
      6 2026-05-09 11:00:00      169.0 6.9         108.0         27.1        52.0    found  24.5 16.0  28.0      40.0      1.0      88.0
      7 2026-05-12 08:00:00       38.8 6.9         109.0         26.8        53.0    found  13.5 12.0  21.0      30.0      1.0      51.0
      8 2026-05-12 14:00:00      766.0 6.9          91.0         26.6        41.0    found  52.7 52.0  68.0      88.0      0.9       NaN
      9 2026-05-15 08:00:00       90.6 6.9         110.0         26.7        53.0 try less  30.0  0.0  30.0      30.0      1.2      75.0
     10 2026-05-17 08:00:00       42.5 6.9         104.0         26.8        50.0    found  14.7 14.0  24.0      24.0      1.2      46.0
   ... 92 more: use --table FILE
   Written: doses.csv
   Written: doses.png


.. figure:: /images/cli/jar_tests_doses.png
   :alt: Best dose of the jar tests against the raw turbidity.
   :align: center
   :width: 85%

   One point for each jar test. ``--test 5`` draws the jars of one of them.

The file has one row for each jar, with its dose (mg/L) and its settled turbidity (NTU). ``doses.csv`` has one row for each test.

Options
-------

.. cli-options:: jar-tests

The same in Python
------------------

.. code-block:: python

   import watex as wx

   tests = wx.JarTest(goal=5).fit("plant/jar_tests.csv")
   tests.to_frame()
   tests.plot()

.. seealso::

   :ref:`guide-jar-tests` explains each status.
