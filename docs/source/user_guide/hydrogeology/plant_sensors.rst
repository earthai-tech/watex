.. _guide-plant-sensors:

Water treatment: Check the sensors
==================================

A sensor in river water works in the worst place of the plant. Mud covers it, a flood takes it to the top of its range, and its pH drifts for months
without a sign. A dose that is calculated from a wrong value is wrong too. :class:`~watex.SensorCheck` looks for five things:

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - Problem
     - What it is
     - Usual cause
   * - ``impossible``
     - Outside what water can have, or outside the instrument
     - A cable, a typing error
   * - ``saturated``
     - At the top of the range
     - A flood. The true value is higher
   * - ``stuck``
     - The same value for too long
     - Dirt, a frozen signal, a value that was copied
   * - ``jump``
     - One or two values far from both sides
     - A bubble, a leaf, the cleaning of the sensor
   * - ``drift``, ``difference``
     - Slowly, or always, away from the hand samples
     - Age, dirt, no calibration

Six months of an invented plant
-------------------------------

:func:`~watex.simulate_plant` gives one row for each hour, with faults on purpose. The turbidity sensor cannot go above 1000 NTU, so ``limits`` says
it. ``samples`` is the water that a person measured by hand every three days:

.. code-block:: pycon

   >>> import watex as wx
   >>> plant = wx.simulate_plant()
   >>> check = wx.SensorCheck(limits={"turbidity": (0, 1000)})
   >>> check = check.fit(plant.records, samples=plant.samples)
   >>> found = check.problems_.groupby(["quantity", "problem"])
   >>> print(found["values"].sum().to_string())
   quantity   problem
   ph         drift        60
   turbidity  jump          6
              saturated    49
              stuck        48

For a drift, ``values`` counts the pairs of a sensor and a sample. Each row of ``problems_`` has its dates, ready for the book of the plant.

.. code-block:: python

   ax = check.plot("turbidity")

.. figure:: /images/user_guide/plant_sensor.png
   :alt: Six months of turbidity, with the stuck, saturated and jumping values.
   :align: center
   :width: 95%

   A flood rises in an hour and falls for days: it is kept. A jump leaves and comes back at once. In July the sensor stays on one value for two days,
   in the middle of a flood.

``clean_`` is the same table without the wrong values. They are missing, and not replaced:

.. code-block:: pycon

   >>> int(check.clean_["turbidity"].isna().sum())
   103

The top of a sensor
-------------------

The saturated values matter most. The sensor says 1000 NTU, and the river had more than 2,300. A dose calculated from 1000 is too low, on the day
when the water is the worst. When a sensor reaches its top, do a :ref:`jar test <guide-jar-tests>`.

A slow drift
------------

A sensor alone never shows its own drift. Hand samples do, from 8 of them:

.. code-block:: pycon

   >>> print(check.drift_.round(2).to_string())
       quantity  pairs  difference  per_month  p_value
   0  turbidity     59       -0.70      -0.35     0.34
   1         ph     60        0.05       0.10     0.00

The pH rises by 0.1 each month against the samples. For turbidity, ``difference`` and ``per_month`` are in percent, and the change is not clear:
chance gives as much in one record of three. WATex reports a drift and does not correct it. The answer is to clean and calibrate the sensor.

A real plant with one value a day
---------------------------------

The file :download:`tarmiya.csv <data/tarmiya.csv>` has 1,206 days of the Tarmiya plant, in Baghdad, from 2022 to 2026:

.. code-block:: pycon

   >>> real = wx.SensorCheck().fit("tarmiya.csv")
   >>> names = ["quantity", "problem", "start", "values", "detail"]
   >>> print(real.problems_[names].to_string())
       quantity problem      start  values            detail
   0  turbidity   stuck 2022-09-26      21  25 for 21 values
   1  turbidity   stuck 2025-01-09      24  15 for 24 values

.. figure:: /images/user_guide/plant_sensor_real.png
   :alt: Raw turbidity of the Tarmiya plant for four years, with two stuck periods.
   :align: center
   :width: 95%

   Two periods have the same turbidity for three weeks or more. The floods reach 2,000 NTU.

This does not prove a fault. The river can be calm, and values written by hand are often rounded. It is a question to ask the plant. With one value a
day, WATex does not look for jumps, because a flood can last only one day.

.. dropdown:: Citation of the data
   :animate: fade-in
   :color: secondary

   Al-Chalabi, S. M. M., Aliesawi, S. A., Abd, D. H. (2026). Multi-Station Drinking Water Treatment Operational and Water-Quality Dataset with
   Chemical-Dosing Reference Tables, Baghdad, Iraq (2022-2026). *Zenodo*, https://zenodo.org/records/22817262. License: CC BY 4.0. Changes: one
   station, seven of its columns, with other names.

How long is too long?
---------------------

A pH with one digit repeats its value all day, and a turbidity with three digits almost never does. So WATex counts how often your sensor repeats a
value. If the chance of a repeat is :math:`p`, a run of :math:`k` equal values in a record of :math:`n` is too long when

.. math::
   :label: eq-stuck-sensor

   k > 1 + \frac{\ln (n / 0.01)}{-\ln p}

Chance alone gives such a run in fewer than one record of 100. The values of the same size decide too, because a display of 0.1 NTU repeats 1.0 often.

On 12 invented plants without faults, 51,840 hours in all, there was no false alarm. With the faults, each stuck sensor and each drift was found.
Real sensors have more kinds of faults than these.

Options and limits
------------------

The same check reads a :ref:`station in a river <guide-station-files>`, with ``site`` to choose one of several.

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Option
     - Default
     - When to change it
   * - ``limits``
     - found alone
     - Give the range of each instrument, from its notice: ``{"turbidity": (0, 1000)}``
   * - ``sensors``
     - raw and settled water
     - Other columns to check, such as ``["chlorine"]``
   * - ``fit(samples=)``
     - none
     - Always, if you have them. Without samples, a drift stays hidden

- A sensor that drifts together with the hand method shows nothing.
- A stop of the plant can look like a fault. Compare with the flow.

.. code-dropdown:: /../scripts/generate_user_guide_jar_tests.py
   :language: python
   :title: View the script of the figures on this page
