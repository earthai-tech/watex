.. _guide-dose-advice:

Water treatment: Advise a dose
==============================

A jar test takes about an hour, and a flood does not wait. Between two tests, the dose can come from the earlier ones: they say which dose each
water needed. :class:`~watex.DoseCurve` uses the turbidity alone. :class:`~watex.DoseAdvisor` adds the other sensors, gives a range, and refuses to
answer when the water is new.

The page uses one year of an invented plant. Its jar tests are read as in :ref:`guide-jar-tests`:

.. code-block:: pycon

   >>> import watex as wx
   >>> plant = wx.simulate_plant(365)
   >>> jars = wx.JarTest(goal=5).fit(plant.jars)

The curve
---------

The dose rises with the turbidity, but much more slowly:

.. math::
   :label: eq-dose-curve

   D = a \, T^{\,b}

with the dose :math:`D` (mg/L) and the raw turbidity :math:`T` (NTU).

.. code-block:: pycon

   >>> curve = wx.DoseCurve().fit(jars)
   >>> print(round(curve.a_, 2), round(curve.b_, 2))
   2.39 0.48
   >>> print(curve.predict([20, 200]).round(1))
   [10.  29.9]

.. figure:: /images/user_guide/dose_curve.png
   :alt: Best dose of 184 jar tests against the raw turbidity, and the curve.
   :align: center
   :width: 85%

   Each point is a jar test. The curve can be printed and put on the wall of the plant.

The advice
----------

.. code-block:: pycon

   >>> advisor = wx.DoseAdvisor().fit(jars)
   >>> water = {
   ...     "turbidity": [35, 180, 4000],
   ...     "ph": [6.9, 6.8, 6.7],
   ...     "conductivity": [110, 90, 80],
   ...     "temperature": [27, 26.5, 26],
   ...     "alkalinity": [54, 42, 35],
   ... }
   >>> advice = advisor.advise(water)
   >>> print(advice[["dose", "low", "high", "decision"]].round(1).to_string())
      dose   low  high         decision
   0  12.7  10.2  15.9          advised
   1  27.4  21.9  34.1          advised
   2   NaN   NaN   NaN  jar test needed
   >>> print(advice["reason"][2])
   The turbidity is higher than in all the jar tests

The third water has no dose, on purpose. No jar test saw 4000 NTU, and a model that has never seen a water guesses. ``advise`` also takes the table
``clean_`` of :class:`~watex.SensorCheck`: a value that was removed gives ``No turbidity``, and not a wrong dose.

Is it better than yesterday's dose?
-----------------------------------

A plant without a model keeps the dose of its last jar test. An advice is useful only if it does better. WATex tests this forward in time: each jar
test is advised by a model that knows only the earlier ones.

.. code-block:: pycon

   >>> print(advisor.comparison_.round(2).to_string())
                  error  bias  too_low
   advisor         5.10 -0.87     0.04
   curve alone     4.85 -0.40     0.03
   last jar test  29.80  2.70     0.30

``error`` is the usual error in percent, and ``too_low`` is the part of the doses that miss the best one by more than 15 percent. Look at it first,
because too little product lets the mud through. Here the other sensors bring nothing more than the turbidity, so the curve is enough. When the
advice is not better than the last jar test, ``fit_log_`` says not to use it.

.. figure:: /images/user_guide/dose_advice.png
   :alt: Doses advised before each jar test against the best dose found by the test, with their ranges.
   :align: center
   :width: 75%

   A point on the green line is a perfect advice. The vertical lines are the ranges.

Do not measure this with days taken at random. The model would learn from Tuesday and Thursday to predict Wednesday. :func:`~watex.validate_in_time`
does the same forward test for any other model.

The range
---------

The range comes from these errors, not from a formula. It becomes wider after a miss and a little narrower after a success, so it follows a plant
that changes. For that, it needs new jar tests:

.. code-block:: python

   advisor.update(new_jars)

Four real rivers
~~~~~~~~~~~~~~~~

The turbidity, the pH, the conductivity, the temperature and the alkalinity of four plants in Baghdad, from 2022 to 2026, are real. Their applied
doses are not published, so the doses here are invented, with a slow change that no sensor sees. The advisor learned on the first half and
advised each day of the second, with about one jar test each week and one update each month:

.. list-table::
   :header-rows: 1
   :widths: 24 19 19 19 19

   * - Plant
     - Usual error
     - Inside the range
     - Same, above 200 NTU
     - Refused days
   * - Kadhimiya
     - 10 %
     - 93 %
     - 89 %
     - 9 %
   * - Karama
     - 11 %
     - 87 %
     - 65 %
     - 11 %
   * - Resafa
     - 9 %
     - 88 %
     - 97 %
     - 5 %
   * - Tarmiya
     - 10 %
     - 90 %
     - 92 %
     - 12 %

The range wants 90 percent, and gets it on average. In the floods of one plant it held only 65 percent. A flood is rare, so few errors come from it.
Do a jar test in each one.

Why not only trees?
-------------------

Boosted trees are strong for tables, but they cannot go above the largest dose that they have seen. In the published jar tests of Baghdad, trees that
learned below 300 NTU gave doses 51 percent too low above it, and the curve 39 percent too high. Neither is good, which is why WATex refuses there.
``correction="trees"`` keeps the curve and lets trees correct only what it leaves.

.. dropdown:: Citation of the data
   :animate: fade-in
   :color: secondary

   Al-Chalabi, S. M. M., Aliesawi, S. A., Abd, D. H. (2026). Multi-Station Drinking Water Treatment Operational and Water-Quality Dataset with
   Chemical-Dosing Reference Tables, Baghdad, Iraq (2022-2026). *Zenodo*, https://zenodo.org/records/22817262. License: CC BY 4.0.

Options and limits
------------------

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Option
     - Default
     - When to change it
   * - ``features``
     - all of them
     - Use only the sensors that work every day. With ``["ph"]``, a lost conductivity does not stop the advice
   * - ``correction``
     - ``"linear"``
     - ``"none"`` with few tests or only a turbidity meter, ``"trees"`` with some hundreds of tests
   * - ``limits``
     - none
     - The lowest and highest dose of your pump: ``(3, 80)``
   * - ``coverage``
     - 0.9
     - 0.8 gives a narrower range that misses more often

- At least 20 jar tests with a best dose are needed, in clear and in muddy water. A whole year is better, with its rainy season.
- Learn from jar tests, not from the doses that the operators gave. These often hold a margin, and the model would learn the margin too.
- After a change of product, start again with new tests.

.. warning::

   This is an advice for the operator, not an automatic control. No real plant has tested it with WATex yet. Compare it with your jar tests for some
   weeks before you follow it.

.. code-dropdown:: /../scripts/generate_user_guide_dose_advice.py
   :language: python
   :title: View the script of the figures on this page
