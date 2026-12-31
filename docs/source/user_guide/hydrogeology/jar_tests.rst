.. _guide-jar-tests:

Water treatment: Jar tests
==========================

River water is often brown. The particles that color it are too small to settle, and they repel each other. A coagulant, usually an aluminium or an
iron salt, makes them stick together, and the flocs fall to the bottom of the tank. Too little product leaves the water cloudy. Too much costs money,
lowers the pH and can make the water cloudy again. How much is enough today?

The usual answer is the :term:`jar test`: the same water in some jars, with a different dose in each one, stirred and left to settle like the plant.
:class:`~watex.JarTest` reads the result.

One test
--------

Write one row for each jar, with the dose in mg/L and the turbidity of the settled water in NTU:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> jars = pd.DataFrame(
   ...     {
   ...         "dose": [10, 20, 30, 40, 50, 60],
   ...         "settled turbidity": [38, 14, 6.0, 3.0, 2.4, 5.5],
   ...     }
   ... )
   >>> test = wx.JarTest(goal=5).fit(jars)
   >>> print(test.dose_.round(1), test.low_, test.high_)
   [32.6] [30.] [40.]

``goal`` is the turbidity that you accept before the filters. Here 30 mg/L is not enough and 40 mg/L is, so the best dose is between them. WATex
places it at 32.6 mg/L, on a straight line for the logarithm of the turbidity. ``low_`` and ``high_`` say how sure this is: a test with jars closer
to each other gives a better answer.

.. code-block:: python

   ax = test.plot()

.. figure:: /images/user_guide/jar_test.png
   :alt: Settled turbidity of six jars against the dose, with the goal and the best dose.
   :align: center
   :width: 75%

   The clearest jar has 50 mg/L, but 33 mg/L already reach the goal. At 60 mg/L the water is cloudy again: this is too much product.

The clearest jar is not the best dose. Between 33 and 50 mg/L, a third of the product only takes the water from 5 to 2.4 NTU, and the filters do
this for less.

Many tests
----------

A plant keeps its tests in a book. Put them in one table, with a column ``test`` or ``date``, and the raw water of each test. The names can be in
French: ``Turbidité brute``, ``Dose coagulant``, ``Turbidité décantée``. The raw water can be written on the first jar only. Here,
:func:`~watex.simulate_plant` invents six months of a plant on a tropical river:

.. code-block:: pycon

   >>> plant = wx.simulate_plant()
   >>> tests = wx.JarTest(goal=5).fit(plant.jars)
   >>> table = tests.to_frame()
   >>> names = ["test", "turbidity", "status", "dose", "low", "high"]
   >>> print(table[names].head(3).round(1).to_string())
     test  turbidity status  dose   low  high
   0    1       19.3  found  10.5  10.0  13.0
   1    2       26.2  found  11.6  10.0  15.0
   2    3       21.1  found   9.2   6.0  10.0

``to_frame`` joins the raw water and the best dose. This is the table to keep: it says which dose each water needed. Without a test name,
``plot`` draws all of them.

.. figure:: /images/user_guide/jar_tests_all.png
   :alt: Best dose of 102 jar tests against the raw turbidity, on logarithmic axes.
   :align: center
   :width: 85%

   A water ten times more turbid needs about three times more product, not ten times. The vertical lines join the two jars around each best dose.

Tests that do not answer
------------------------

Some tests do not hold the answer, and it is better to know it than to use a wrong dose:

.. code-block:: pycon

   >>> print(table["status"].value_counts().to_string())
   status
   found       88
   try less    14
   >>> print(tests.fit_log_[0])
   14 tests (9, 19, 29, ...) already reached the goal with the smallest dose. Start the next ones lower.

.. list-table::
   :header-rows: 1
   :widths: 18 44 38

   * - ``status_``
     - What the jars show
     - What to do
   * - ``"found"``
     - One jar misses the goal, and the next one reaches it
     - Use ``dose_``, between ``low_`` and ``high_``
   * - ``"try less"``
     - The smallest dose is already enough
     - Start lower. ``dose_`` is the highest that the best dose can be
   * - ``"try more"``
     - No jar reaches the goal, and the largest dose is the best one
     - Go higher. ``dose_`` is NaN
   * - ``"not reached"``
     - No jar reaches the goal, and more product does not help
     - Look at the pH and the alkalinity, or try another product

``too_much_`` gives the dose from which the water is cloudy again: 1.5 times the clearest jar, and at least 1 NTU more.

How sure is it?
---------------

On 12 invented plants with 1,211 jar tests and an error of 6 percent on each jar, the usual error of ``dose_`` was 1.6 percent. The true dose was
between ``low_`` and ``high_`` in 96 percent of the tests. A real jar test is less regular than this, and it repeats the plant only if the stirring
and the settling are the same. WATex cannot see that from the numbers.

.. warning::

   Settled water is not drinking water. It must still be filtered and disinfected, and tested for germs. Give the final decision on a dose to
   the operator of the plant.

Options and limits
------------------

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Option
     - Default
     - When to change it
   * - ``goal``
     - 5 NTU
     - Always use the value of your plant. A plant without a good filter needs less
   * - ``fit(columns=)``
     - found alone
     - A column was not recognized: ``{"my name": "dose"}``
   * - ``plot(test)``
     - all of them
     - The name of one test

- A dose can be written for the pure salt or for the product as it is sold. WATex does not know which: use only one of them in a table.
- Tests with two products must not be in the same table.
- Without a column ``test``, write the jars from the smallest dose to the largest. A dose that falls begins a new test.

Your own plant
--------------

This script does all the steps with your files: sensors, jar tests, advice and forecast. Run it with
``python study_treatment.py records.csv jar_tests.csv --samples samples.csv``. Without files, it uses an invented plant. In a terminal, use
:ref:`watex jar-tests <cli-jar-tests>`. :ref:`example-dose-flood` is a complete study.

.. code-dropdown:: /../scripts/study_treatment.py
   :language: python
   :title: View the script: study_treatment.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   plant_sensors
   dose_advice
   plant_operation
   flood_forecast

.. code-dropdown:: /../scripts/generate_user_guide_jar_tests.py
   :language: python
   :title: View the script of the figures on this page
