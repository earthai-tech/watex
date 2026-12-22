.. _cli-water:

watex water: quality of water
=============================

.. rst-class:: wx-app-lead

Compare water samples with the limits for drinking, find their type, and propose treatments.

First run
---------

.. code-block:: console

   $ watex example water samples.csv
   Written: samples.csv
   $ watex water samples.csv --view limits --figure limits.png
   Water quality
     site           F1, F2, F3, F4
     status         no limit passed, above a health limit, above a health limit, poor acceptability
     water_type     Ca-HCO3, mixed-Cl, Na-HCO3, Ca-HCO3
     balance_error  -0.6755, -2.153, -1.045, 17.33 %
     tds            205.7, 405.1, 305.2, 288.5 mg/L
     hardness       169.3, 223.9, 38.94, 269.6 mg/L of CaCO3
     sar            0.4682, 1.309, 7.67, 0.795
     (note: Columns were read: Ca as calcium, Mg as magnesium, Na as sodium, K as
      potassium, HCO3 as bicarbonate, Cl as chloride, SO4 as sulfate, NO3 as
      nitrate, F as fluoride. The ionic balance is wrong by more than 10% for F4.
      Check the units, or ask for a new analysis. No E. coli count was given.
      Chemistry alone does not show that the water is safe to drink.)
   Written: limits.png

The four samples are **invented**, to show the four answers that you can get.

.. figure:: /images/cli/water_limits.png
   :alt: Each substance of four samples against its limit.
   :align: center
   :width: 100%

   Each value against its limit. F2 has too much nitrate, and F3 too much fluoride.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``status``
     - The worst answer for each sample. A health limit matters more than taste.
   * - ``water_type``
     - Main ions of the water
   * - ``balance_error``
     - The positive and the negative ions must be equal. More than 10% means a wrong value or a wrong unit.
   * - ``tds``, ``hardness``
     - Dissolved salts and hardness
   * - ``sar``
     - Risk for the soil when the water is used for irrigation

.. warning::

   Chemistry alone does not show that a water is safe to drink. Ask for a count of *E. coli* too, in a
   column ``e_coli``.

What the command does
---------------------

1. It finds the substances by their names or their symbols, and turns them into mg/L.
2. It compares each one with its limit, for health or for taste.
3. It compares the positive and the negative ions, which must be equal. This shows many errors of a laboratory.
4. It names the type of the water from its main ions, and calculates the hardness and the risk for irrigation.

The limits are those of the WHO for drinking, and of the FAO for irrigation.

The file
--------

One row for each sample, and one column for each substance, such as ``Ca``, ``NO3`` or ``fluoride``.
The ions are in mg/L. For another unit, use ``--unit meq/L``, or write it in the name of the column,
such as ``As (µg/L)``.

Treatments
----------

``--treatment`` proposes what can bring each value under its limit, up to a size: ``home``, ``village``
or ``plant``:

.. code-block:: console

   $ watex water samples.csv --treatment home
   Water quality
     site           F1, F2, F3, F4
     status         no limit passed, above a health limit, above a health limit, poor acceptability
     water_type     Ca-HCO3, mixed-Cl, Na-HCO3, Ca-HCO3
     balance_error  -0.6755, -2.153, -1.045, 17.33 %
     tds            205.7, 405.1, 305.2, 288.5 mg/L
     hardness       169.3, 223.9, 38.94, 269.6 mg/L of CaCO3
     sar            0.4682, 1.309, 7.67, 0.795
     (note: Columns were read: Ca as calcium, Mg as magnesium, Na as sodium, K as
      potassium, HCO3 as bicarbonate, Cl as chloride, SO4 as sulfate, NO3 as
      nitrate, F as fluoride. The ionic balance is wrong by more than 10% for F4.
      Check the units, or ask for a new analysis. No E. coli count was given.
      Chemistry alone does not show that the water is safe to drink.)

   F2, nitrate: remove 46% or more
     reverse osmosis: removes 80%, enough: yes
       Remove iron, manganese and turbidity first. It needs power and wastes salty water.
   F2, hardness: remove 11% or more
     cation exchange: no usual figure, enough: to test
       Remove iron, manganese and turbidity first. It adds sodium.
   F3, fluoride: remove 42% or more
     bone char filter: no usual figure, enough: to test
       Replace it in time. Ask the users first.
     activated alumina: removes 80%, enough: yes
       Best near pH 5.5. The waste of its regeneration is toxic.
     reverse osmosis: removes 80%, enough: yes
       Remove iron, manganese and turbidity first. It needs power and wastes salty water.
   F4, hardness: remove 26% or more
     cation exchange: no usual figure, enough: to test
       Remove iron, manganese and turbidity first. It adds sodium.

"To test" means that no usual figure exists, so try the treatment on the water itself. This is a first
choice, not a design.

Piper diagram
-------------

The default figure compares the main ions. Waters of the same origin are close to each other:

.. code-block:: console

   $ watex water samples.csv --figure piper.png --table quality.xlsx
   Water quality
     site           F1, F2, F3, F4
     status         no limit passed, above a health limit, above a health limit, poor acceptability
     water_type     Ca-HCO3, mixed-Cl, Na-HCO3, Ca-HCO3
     balance_error  -0.6755, -2.153, -1.045, 17.33 %
     tds            205.7, 405.1, 305.2, 288.5 mg/L
     hardness       169.3, 223.9, 38.94, 269.6 mg/L of CaCO3
     sar            0.4682, 1.309, 7.67, 0.795
     (note: Columns were read: Ca as calcium, Mg as magnesium, Na as sodium, K as
      potassium, HCO3 as bicarbonate, Cl as chloride, SO4 as sulfate, NO3 as
      nitrate, F as fluoride. The ionic balance is wrong by more than 10% for F4.
      Check the units, or ask for a new analysis. No E. coli count was given.
      Chemistry alone does not show that the water is safe to drink.)
   Written: quality.xlsx
   Written: piper.png

.. figure:: /images/cli/water_piper.png
   :alt: Piper diagram of four samples.
   :align: center
   :width: 100%

   The four samples have different origins.

Answers for a sample
--------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - ``status``
     - What to do
   * - ``no limit passed``
     - Nothing for these substances. Check that the germs were counted too.
   * - ``poor acceptability``
     - The water is not dangerous, but people may refuse it for its taste or its deposits, and go back to a worse source.
   * - ``above a health limit``
     - Do not drink it for years without a treatment. See ``--treatment``.

Limits of your country
----------------------

A national limit can differ from that of the WHO. ``--limits`` replaces it, for one substance each time:

.. code-block:: console

   $ watex water samples.csv --limits fluoride=3 --limits nitrate=100
   Water quality
     site           F1, F2, F3, F4
     status         no limit passed, poor acceptability, no limit passed, poor acceptability
     water_type     Ca-HCO3, mixed-Cl, Na-HCO3, Ca-HCO3
     balance_error  -0.6755, -2.153, -1.045, 17.33 %
     tds            205.7, 405.1, 305.2, 288.5 mg/L
     hardness       169.3, 223.9, 38.94, 269.6 mg/L of CaCO3
     sar            0.4682, 1.309, 7.67, 0.795
     (note: Columns were read: Ca as calcium, Mg as magnesium, Na as sodium, K as
      potassium, HCO3 as bicarbonate, Cl as chloride, SO4 as sulfate, NO3 as
      nitrate, F as fluoride. The ionic balance is wrong by more than 10% for F4.
      Check the units, or ask for a new analysis. No E. coli count was given.
      Chemistry alone does not show that the water is safe to drink.)

F2 and F3 are no longer above a health limit, although the water is the same. Write the limits that you used beside each
result.

Units
-----

A laboratory can write the ions in mg/L, in meq/L or in mmol/L. A wrong unit is easy to see, because the
``balance_error`` becomes large for all the samples at once. When only one sample is wrong, as F4 here, the fault is in
that analysis.

The table of samples
--------------------

``--table`` writes one row for each sample, with the columns of the first table of this page: ``site``, ``status``,
``water_type``, ``balance_error``, ``tds``, ``hardness`` and ``sar``. ``watex rank`` does not use them: a place with much
water can still have a bad one.

Options
-------

.. cli-options:: water

The same in Python
------------------

.. code-block:: python

   import watex as wx

   water = wx.WaterQuality(limits={"nitrate": 50})
   water.fit("samples.csv")
   print(water.summary())
   water.treatment("village")
   water.plot("piper")

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``The ionic balance is wrong by more than 10%``
     - Check the units, then the analysis. Do not interpret this sample before.
   * - ``No substance was found``
     - Use names such as ``Ca`` or ``calcium``, or ``--columns``.

.. seealso::

   :ref:`guide-water` explains the limits and the treatments, and :ref:`guide-water-file` the file of the
   laboratory.
