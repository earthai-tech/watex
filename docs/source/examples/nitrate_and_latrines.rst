.. _example-nitrate:

Nitrate before and after new latrines
=====================================

A town built closed latrines in one of its two districts. Two years later, the nitrate of the wells is lower, and the report says that the work succeeded. Is it true?
This study asks what would have happened without the work. The 24 wells are invented.

Each well was sampled in the same month of 2024 and 2026. Twelve are in the district with the new latrines, and twelve in the other one, where nothing was done:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> nitrate = {
   ...     "new latrines": {
   ...         2024: [127, 72, 53, 31, 46, 67, 56, 43, 73, 87, 63, 75],
   ...         2026: [54, 39, 30, 17, 39, 37, 30, 24, 41, 49, 43, 41],
   ...     },
   ...     "no change": {
   ...         2024: [58, 122, 57, 45, 84, 64, 23, 44, 68, 53, 63, 101],
   ...         2026: [45, 85, 46, 32, 65, 50, 19, 26, 53, 34, 45, 80],
   ...     },
   ... }
   >>> table = pd.DataFrame(
   ...     [
   ...         {"district": district, "well": i, "year": year, "NO3": value}
   ...         for district, years in nitrate.items()
   ...         for year, values in years.items()
   ...         for i, value in enumerate(values)
   ...     ]
   ... )

Fall in both districts
----------------------

Compare each well with itself, in each district:

.. code-block:: pycon

   >>> for district, part in table.groupby("district"):
   ...     study = wx.GroupComparison(group="year", paired_by="well", scale="log")
   ...     row = study.fit(part, quantities=["NO3"]).table_.iloc[0]
   ...     kept = 100 / row[["difference", "high", "low"]].astype(float)
   ...     print(f"{district}: {kept.iloc[0]:.0f} % stays ({kept.iloc[1]:.0f} to {kept.iloc[2]:.0f})")
   new latrines: 56 % stays (54 to 62)
   no change: 74 % stays (68 to 79)

The nitrate fell in the district without any work too. The rain of these two years was perhaps stronger, and more water carries the same nitrate. The report
gave this gift of the sky to the latrines.

.. figure:: /images/examples/nitrate_wells.png
   :alt: Nitrate of each well in 2024 and 2026, in both districts.
   :align: center
   :width: 95%

   Each line is a well. Both districts improve, and the one with the latrines more.

Part of the latrines
--------------------

What stays in the first district, divided by what stays in the second, is the part of the work:

.. code-block:: pycon

   >>> wide = table.pivot(index=["district", "well"], columns="year", values="NO3")
   >>> ratio = (wide[2026] / wide[2024]).rename("stays").reset_index()
   >>> effect = wx.GroupComparison(group="district", scale="log")
   >>> effect = effect.fit(ratio[["district", "stays"]])
   >>> effect.table_[["first", "second", "difference", "low", "high", "result"]].round(2)
             first     second  difference  low  high            result
   0  new latrines  no change        0.73  0.7  0.85  no change higher

The latrines alone took away 27 percent of the nitrate, with an interval that excludes "nothing". The rest of the fall came by itself, and can go
away by itself in a dry year.

.. figure:: /images/examples/nitrate_effect.png
   :alt: Part of the nitrate that stays in each well, for both districts.
   :align: center
   :width: 75%

   The part of the nitrate that stays in each well. The lines are the medians.

Wells that people can drink from
--------------------------------

The limit for health is 50 mg/L. Count the wells above it:

.. code-block:: pycon

   >>> samples = table.assign(site=table["district"] + ", " + table["year"].astype(str))
   >>> water = wx.WaterQuality().fit(samples[["site", "NO3"]])
   >>> above = pd.Series(water.status_ == "above a health limit")
   >>> above.groupby(samples["site"]).sum()
   site
   new latrines, 2024    9
   new latrines, 2026    1
   no change, 2024       9
   no change, 2026       4
   dtype: int64

.. figure:: /images/examples/nitrate_limit.png
   :alt: Number of wells above 50 mg/L in each district and year.
   :align: center
   :width: 75%

   The wells above the limit, out of twelve in each district.

Decision
--------

- Build the same latrines in the second district, where several wells are still above the limit.
- Close the last well above the limit in the first district for babies, who are the most in danger.
- Sample the same 24 wells in the same month of 2028. Do not replace a dry well by another one.

.. important::

   Keep a group without the work in every project. Without it, this study would have announced a fall of 44 percent for the latrines, and not of 27.

.. warning::

   The districts were not drawn at random. If the first one has younger wells or another soil, a part of the difference comes from there. Write it in the report.

:ref:`guide-small-groups` explains the test and its intervals, and :ref:`guide-water` the limits.

.. code-dropdown:: /../scripts/generate_example_nitrate_and_latrines.py
   :language: python
   :title: View the script of the figures on this page
