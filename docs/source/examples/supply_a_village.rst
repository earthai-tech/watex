.. _example-village:

Water supply of a village
=========================

The borehole is drilled and gives water. The village has 1500 people. Before a pump is
bought, two questions remain: can the borehole keep the flow for years, and
can people drink the water? The numbers of this example are invented, with usual values
for hard rock.

The test lasted two days at 6 m3/h, with the level measured in the borehole. The water
can fall by 7 m before it reaches the pump:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> field = pd.DataFrame(
   ...     {
   ...         "time": [1, 3, 10, 30, 100, 300, 1000, 2880],
   ...         "drawdown": [3.1, 3.5, 3.9, 4.3, 4.7, 5.1, 5.5, 5.9],
   ...     }
   ... )
   >>> test = wx.PumpingTest().fit(field, pumping_rate=6)
   >>> flow = float(test.long_term_yield(available_drawdown=7, years=10))
   >>> round(flow, 1)
   4.9

The flow of the test cannot be kept for ten years, and 4.9 m3/h can. This supposes that
the pump never stops and that it never rains, which is careful. It also supposes that the
aquifer has no limit that two days could not show. What does the village need? With 20 litres a day for each person, and a pump that works 10 hours a day:

.. code-block:: pycon

   >>> need = 1500 * 20 / 1000  # m3 a day
   >>> need / 10, round(flow * 10)
   (3.0, 49)

The pump has to give 3 m3/h, less than the borehole can. In 10 hours at its full
flow, the borehole would give 49 m3 for the 30 m3 that the village needs.

.. figure:: /images/examples/village_supply.png
   :alt: Drawdown at two flows during ten years, and the substances of the water.
   :align: center
   :width: 100%

   Left: the test and its extension to ten years, at the flow of the test and at the
   long-term yield. Right: each substance divided by its limit.

.. figure:: /images/examples/village_hours.png
   :alt: Water of a day against the hours of pumping, for two flows, with the need of the village.
   :align: center
   :width: 85%

   The points show the hours that give 30 m3: 10 hours with a pump of 3 m3/h, and about 6 hours
   at the long-term yield.

The quantity is there. The laboratory gives the quality:

.. code-block:: pycon

   >>> lab = pd.DataFrame(
   ...     {
   ...         "site": ["Village"],
   ...         "Ca": [30], "Mg": [9], "Na": [38], "K": [3],
   ...         "HCO3": [205], "Cl": [14], "SO4": [9], "NO3": [6],
   ...         "F": [2.1], "Fe": [0.1], "E. coli": [0],
   ...     }
   ... )
   >>> water = wx.WaterQuality().fit(lab)
   >>> water.status_[0], round(float(water.balance_error_[0]), 1)
   ('above a health limit', -2.2)
   >>> water.exceedances_[["substance", "value", "limit"]]
     substance  value  limit
   0  fluoride    2.1    1.5

The analysis is balanced, so it can be trusted, and it finds one problem: too much
fluoride, which damages teeth and bones after years. A treatment for a village is
needed before the water is drunk:

.. code-block:: pycon

   >>> plan = water.treatment("village")
   >>> plan[["treatment", "needed", "removes", "enough"]].round()
                       treatment  needed  removes   enough
   0            bone char filter    29.0      NaN  to test
   1           activated alumina    29.0     80.0      yes
   2  coagulation and filtration    29.0     50.0      yes
   3             reverse osmosis    29.0     80.0      yes

.. figure:: /images/examples/village_treatment.png
   :alt: Fluoride that stays in the water after three treatments, against the limit.
   :align: center
   :width: 85%

   The fluoride that stays, with the usual effect of each treatment. The bone char filter has no
   usual value, so it is not here.

The water must lose 29 percent of its fluoride, and three treatments usually remove
more than that. The borehole can supply the village if one of them is built with
the pump, and if somebody is trained and paid to run it.

.. warning::

   Test the treatment on this water before you buy it, and have the germs
   counted regularly: one analysis without *E. coli* says nothing about next month.

:ref:`guide-pumping` and :ref:`guide-water` explain the two methods.

.. code-dropdown:: /../scripts/generate_example_supply_a_village.py
   :language: python
   :title: View the script of the figures on this page
