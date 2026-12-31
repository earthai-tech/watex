.. _example-dose-flood:

Dose of coagulant for a flood tonight
=====================================

It is 14:00 on 29 December. The river of a treatment plant is clear, at 30 NTU, but the rain gauge upstream has just filled. The team of the day leaves at
18:00. Which dose must the night use, and is there enough product?

The plant is invented, so the true answer is known. Its book has eight months of sensors, jar tests and hand samples. The study uses only what was
written before 14:00:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> plant = wx.simulate_plant(365)
   >>> now = pd.Timestamp("2026-12-29 14:00")
   >>> book, jars, hand = (t[t["date"] <= now] for t in plant[:3])

Values that can be trusted
--------------------------

The turbidity sensor stops at 1000 NTU. :class:`~watex.SensorCheck` takes out what it got wrong:

.. code-block:: pycon

   >>> check = wx.SensorCheck(limits={"turbidity": (0, 1000)})
   >>> check = check.fit(book, samples=hand)
   >>> print(check.problems_.groupby("problem")["values"].sum().to_string())
   problem
   jump          3
   saturated    94
   stuck        48

Water at 18:00
--------------

:class:`~watex.TurbidityForecast` learned from the earlier storms how the rain becomes mud. It announced 90 percent of the known floods four hours
before, with one false alert in three months:

.. code-block:: pycon

   >>> storm = wx.TurbidityForecast("4h").fit(check.clean_)
   >>> tonight = storm.predict()
   >>> print(tonight.drop(columns="date").round(2).to_string(index=False))
    now  forecast    low   high  chance  warning
   29.6    585.44 285.08 998.99    0.98     True

The flood is almost sure. Its size is not: from 285 to 1000 NTU.

Dose for this water
-------------------

The plant has done 143 jar tests so far. :class:`~watex.DoseAdvisor` learns the dose from them, with the turbidity alone, because only the
turbidity is forecast:

.. code-block:: pycon

   >>> tests = wx.JarTest(goal=5).fit(jars)
   >>> advisor = wx.DoseAdvisor(correction="none").fit(tests)
   >>> print(advisor.comparison_["error"].round(1)["last jar test"])
   37.1
   >>> print(round(advisor.error_, 1))
   5.3
   >>> levels = tonight[["now", "low", "forecast", "high"]].iloc[0]
   >>> advice = advisor.advise({"turbidity": levels.to_numpy()})
   >>> advice.index = levels.index
   >>> print(advice[["dose", "low", "high"]].round(1).to_string())
             dose   low  high
   now       11.8  10.2  13.7
   low       34.8  30.0  40.4
   forecast  49.0  42.2  56.9
   high      63.3  54.5  73.5

.. figure:: /images/examples/flood_forecast.png
   :alt: Turbidity before 14:00, the forecast for 18:00 with its range, and what the river did.
   :align: center
   :width: 85%

   The point is the forecast made at 14:00, with its range. The dotted line is what the river did after, which the study did not know.

Product for the night
---------------------

The plant takes 400 m3/h, the tank of the pump has 100 g/L of alum, and the store has 1500 kg:

.. code-block:: pycon

   >>> plan = wx.DosePlan("alum", solution=100, stock=1500)
   >>> plan = plan.fit(advice["dose"], flow=400, alkalinity=50)
   >>> names = ["kg_per_hour", "pump", "alkalinity_left"]
   >>> print(plan.to_frame()[names].round(1).to_string())
             kg_per_hour   pump  alkalinity_left
   now               4.7   47.3             44.0
   low              13.9  139.2             32.4
   forecast         19.6  196.1             25.3
   high             25.3  253.0             18.1
   >>> print(round(plan.stock_days_worst_, 1))
   2.5

What the night would have been
------------------------------

The river passed 770 NTU at 18:00 and 990 at 19:00, near the high end of the forecast. With the turbidity of each hour, the advice followed it:

.. code-block:: pycon

   >>> night = plant.records.set_index("date")["2026-12-29 14:00":]
   >>> night = night.iloc[:10:3]
   >>> doses = advisor.advise(night[["turbidity"]])
   >>> best = plant.truth.set_index("date")["dose"]
   >>> table = pd.DataFrame(
   ...     {
   ...         "kept": night["dose"],
   ...         "advised": doses["dose"].round(),
   ...         "best": best[night.index].round(),
   ...         "settled": night["settled_turbidity"],
   ...     }
   ... )
   >>> table.index = table.index.strftime("%H:%M")
   >>> print(table.to_string())
          kept  advised  best  settled
   date                               
   14:00  16.0     12.0  12.0      2.4
   17:00  43.0     50.0  52.0      6.8
   20:00  43.0     61.0  61.0     24.3
   23:00  82.0     58.0  59.0     10.3

.. figure:: /images/examples/flood_doses.png
   :alt: Applied, advised and best dose during the night, and the settled turbidity of the plant.
   :align: center
   :width: 85%

   The operator did one jar test at 15:00 and kept its dose until 21:00, while the river became twice as muddy. The settled water passed 24 NTU.

The operator was not careless: the jar test of 15:00 was right for the water of 15:00. The flood went on after it.

Decision
--------

- Before 18:00, prepare solution for 250 L/h, the high end, and not for the middle. Product that is ready and not used costs nothing.
- At 18:00, start from 49 mg/L, then follow the turbidity of each hour. Do a jar test as soon as the water is brown, and one more if it passes twice
  the turbidity of the first one.
- Order alum tomorrow: the stock lasts 2.5 days at the highest dose.
- Keep hydrated lime ready. At 63 mg/L, only 18 mg/L of alkalinity stays, so measure the pH.

.. warning::

   This plant is invented, and its river is simpler than a real one. No real plant has tested this chain yet. Compare it with your own jar tests for some
   weeks, and let the operator decide.

:ref:`guide-dose-advice` explains the range of the dose, :ref:`guide-flood-forecast` a real river where the forecast fails, and :ref:`guide-plant-sensors` the check of
the sensors.

.. code-dropdown:: /../scripts/generate_example_dose_in_a_flood.py
   :language: python
   :title: View the script of the figures on this page
