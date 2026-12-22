.. _guide-water-file:

Read a laboratory file without a mistake
========================================

Most errors in water quality are not in the water. They are in the units. An arsenic in µg/L that is read
in mg/L makes every sample a poison, and a nitrate written as nitrogen hides a real danger. This
page takes a file with these two traps, and repairs it.

Read the log first
------------------

Two boreholes were analyzed. The values are invented, and the file looks normal:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> lab = pd.DataFrame(
   ...     {
   ...         "Forage": ["F1", "F2"],
   ...         "Ca": [48, 60],
   ...         "Mg": [12, 18],
   ...         "Na": [14, 45],
   ...         "K": [2, 6],
   ...         "HCO3": [214, 150],
   ...         "Cl": [12, 85],
   ...         "SO4": [8, 25],
   ...         "NO3-N": [0.9, 20.8],
   ...         "As": [2, 14],
   ...         "Pb (µg/L)": ["<20", "3"],
   ...     }
   ... )
   >>> water = wx.WaterQuality().fit(lab)
   >>> for line in water.fit_log_:
   ...     if "was read as" not in line:
   ...         print("-", line)
   - Columns that were not read: NO3-N.
   - Values below a detection limit were replaced with half the limit: lead.
   - `arsenic` reaches 14 mg/L, which is very unusual. If it is in µg/L, name the column 'arsenic (µg/L)'.
   - The ionic balance is wrong by more than 10% for F2. Check the units, or ask for a new analysis.
   - The detection limit of 'lead' is above 0.01 mg/L for F1, so it cannot be compared.
   - No E. coli count was given. Chemistry alone does not show that the water is safe to drink.

Four of these lines need an answer before any result is used:

- ``NO3-N`` was not read, so the nitrate of this water is unknown.
- The arsenic is a thousand times too high. The laboratory gave µg/L.
- The balance of F2 is wrong, because its nitrate is missing.
- The lead of F1 cannot be judged: the laboratory sees nothing below 20 µg/L, and the limit is
  10 µg/L. Ask for a better method.

Nitrate or nitrogen
-------------------

Some laboratories give the weight of the nitrogen in the nitrate, and others the weight of the whole ion. The ion is
4.43 times heavier. The limit of 50 mg/L of nitrate is 11.3 mg/L of nitrogen, so 20.8 looks safe
and is not. Convert the column, and give the unit of the arsenic in its name:

.. code-block:: pycon

   >>> right = lab.rename(columns={"As": "As (µg/L)"})
   >>> right["NO3"] = 4.43 * right.pop("NO3-N")
   >>> water = wx.WaterQuality().fit(right)
   >>> water.balance_error_.round(1)
   array([-0.4, -2.1])
   >>> columns = ["site", "substance", "value", "limit", "kind"]
   >>> print(water.exceedances_[columns].round(3).to_string(index=False))
   site substance   value  limit          kind
     F2   nitrate  92.144  50.00        health
     F2   arsenic   0.014   0.01        health
     F2  hardness 223.946 200.00 acceptability

The balance is good now, and this is the proof that the conversion was right: with a wrong nitrate, F2 did not
balance. F2 passes the limits of nitrate and arsenic. F1 is above no limit, but its lead is still
unknown.

Which unit does the file have?
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - In the file
     - What to write
   * - All the ions in meq/L or mmol/L
     - ``wx.WaterQuality(unit="meq/L")``
   * - One column in another unit
     - Its unit in the name: ``"As (µg/L)"``
   * - A name that is not recognized
     - ``fit(lab, columns={"Dureté Ca": "calcium"})``
   * - Alkalinity in mg/L of CaCO3
     - ``alkalinity``, and the bicarbonate is calculated
   * - ``<0.01``
     - Leave it. Do not replace it with 0

A zero is a measurement, and an empty cell is a question. When a substance was not analyzed, leave the cell empty.

.. important::

   One sample is one day. The nitrate and the germs often rise with the first rains, when they wash the ground.
   Take a sample in the dry season and one in the rainy season, and put them on two rows.

With a clean file, :ref:`guide-water` reads the results and compares the treatments.
