.. _example-mine-water:

Water of a mine for a village
=============================

A mine pumps water day and night to keep its pit dry. A town nearby needs 300 m3/day, and its farmers ask for 100 more. Can the mine give this water, what must be built, and who pays?

The mine is invented, with thirteen samples over one year, its pumped flow and a pilot. Each step can stop the project:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> mine = wx.simulate_mine_water()
   >>> wet = [5, 6, 7, 10, 11]

Water for the next ten years
----------------------------

The mean flow of the year gives the conductivity of the rock around the pit. The mine will go from 50 to 70 m below the water table:

.. code-block:: pycon

   >>> flow = mine.flow["flow"]
   >>> print(round(flow.mean()), round(flow.min()))
   716 505
   >>> ground = {"radius": 150, "recharge": 100, "rain": 1200}
   >>> today = wx.PitInflow(depth=50, conductivity=1e-6, **ground).fit(flow.mean())
   >>> deeper = wx.PitInflow(depth=70, conductivity=today.conductivity_, **ground).fit()
   >>> print(round(deeper.flow_))
   933

There is enough water, and there will be more. The plans still use the lowest day of the year, not the mean. When the mine closes, the water stops, so the town must know this date.

Good for which use
------------------

.. code-block:: pycon

   >>> source = wx.WaterSource(wet_months=wet).fit(mine.samples)
   >>> table = source.table_.set_index("substance")
   >>> above = table[table["status"] == "above the limit"]
   >>> print(above[["median", "design", "limit"]].round(3).to_string())
              median   design  limit
   substance
   e_coli     12.000   45.000   0.00
   turbidity  24.000  267.311   4.00
   iron        0.850    2.023   0.30
   manganese   0.107    0.519   0.08
   arsenic     0.027    0.063   0.01
   >>> print(table.index[table["status"] == "not proved"].tolist())
   ['cadmium', 'nitrate', 'lead', 'ph']

Nobody can drink it as it is. Lead, cadmium and nitrate never passed their limit, but 13 samples do not prove that they will not.

Treatment of the worst day
--------------------------

The pilot measured what its first two steps remove. :class:`~watex.TreatmentTrain` adds the rest from the guidelines of the World Health Organization:

.. code-block:: pycon

   >>> pilot = {
   ...     "aeration and filtration": {"iron": (80, 95)},
   ...     "coagulation and filtration": {
   ...         "turbidity": (98.8, 99.7), "lead": (50, 80), "iron": (50, 80),
   ...     },
   ... }
   >>> train = wx.TreatmentTrain(
   ...     [
   ...         "aeration and filtration", "coagulation and filtration",
   ...         "reverse osmosis", "limestone filter", "chlorination",
   ...     ],
   ...     removals=pilot,
   ...     recovery={"reverse osmosis": 0.75},
   ... ).fit(source)
   >>> enough = train.table_.set_index("substance")["enough"]
   >>> print(enough.value_counts().to_string())
   enough
   yes        11
   to test     2
   >>> print(enough.index[enough == "to test"].tolist())
   ['manganese', 'ph']

No substance fails. Two must be measured on the pilot before anybody builds the plant.

Where each cubic metre goes
---------------------------

The reverse osmosis loses a quarter of its water. The field comes after the town:

.. code-block:: pycon

   >>> shares = wx.WaterShares(
   ...     {"drinking": 300, "irrigation": 100},
   ...     recovery={"drinking": train.recovery_},
   ... ).fit(mine.flow)
   >>> print(shares.shares_.round(2).to_string(index=False))
          use  asks  gets  served
     drinking 300.0 300.0     1.0
   irrigation 100.0 100.0     1.0
   >>> ends = train.table_.set_index("substance")["treated"]
   >>> raw = table["median"][["arsenic", "nitrate"]]
   >>> clean = {"drinking": ends[["arsenic", "nitrate"]].to_dict()}
   >>> print(shares.quality(raw.to_dict(), clean).round(3).to_string(index=False))
   substance    raw  released  ratio
     arsenic  0.027     0.048  1.773
     nitrate 29.900    45.926  1.536

.. figure:: /images/examples/mine_water_shares.png
   :alt: Water of each day for the town, the field, the waste and the river.
   :align: center
   :width: 95%

   Both uses have their water every day of the year, also in the dry season.

The released water has 1.8 times the arsenic of the raw one. This is the hidden cost of the plant: the waste needs its own basin, or the permission of the
authority.

Water for the field
-------------------

.. code-block:: pycon

   >>> farm = wx.WaterSource(wet_months=wet, use="irrigation").fit(mine.samples)
   >>> field = wx.IrrigationPlan(100, days=150, crop="maize").fit(farm)
   >>> print(round(field.area_, 1), round(field.depth_), field.status_)
   1.3 1178 above a limit
   >>> bad = field.table_[field.table_["status"] == "above the limit"]
   >>> print(bad[["substance", "value", "adjusted"]].round(3).to_string(index=False))
   substance  value  adjusted
   manganese  0.519      0.17

The raw water brings too much manganese, even on 150 dry days. The first step of the plant removes a part of it, so the field could take its water
after this step. Measure it there first. Until then, the field waits.

Each day before distribution
----------------------------

The pilot treated one batch each day. The rule is simple: without a result, no water leaves:

.. code-block:: pycon

   >>> gate = wx.BatchRelease(["e_coli", "turbidity", "ph", "chlorine", "arsenic"])
   >>> gate = gate.fit(mine.batches)
   >>> print(gate.released_, gate.held_, gate.rejected_, round(100 * gate.worst_, 1))
   351 8 6 3.3

Fourteen days in the year, the town needs another source or a full tank. Up to 3.3 percent of the days can be bad.

Price of a cubic metre
----------------------

.. code-block:: pycon

   >>> lines = pd.DataFrame(
   ...     [
   ...         ("water sold", "income", "m3", 500, 450, 520, None),
   ...         ("chemicals", "cost", "m3", 130, 100, 180, None),
   ...         ("energy", "cost", "m3", 70, 55, 100, None),
   ...         ("staff", "cost", "year", 15e6, 14e6, 18e6, None),
   ...         ("analyses", "cost", "year", 5e6, 4e6, 8e6, None),
   ...         ("plant", "investment", None, 60e6, 50e6, 90e6, 12),
   ...     ],
   ...     columns=["name", "kind", "basis", "amount", "low", "high", "life"],
   ... )
   >>> paper = wx.ServiceCost(300).fit(lines)
   >>> print(f"{paper.result_:,.0f} {paper.break_even_:.0f}")
   7,850,000 228
   >>> real = wx.ServiceCost(300, load=(0.6, 0.85, 1)).fit(lines)
   >>> print(f"{real.result_:,.0f} {real.loss_chance_:.2f} {real.price('water sold'):.0f}")
   2,922,500 0.71 571

.. figure:: /images/examples/mine_water_cost.png
   :alt: Result of the year for each flow, with its range.
   :align: center
   :width: 95%

   The plan wins money at 300 m3/day. In the expected flow, the part in color, seven draws of ten lose money.

Decision
--------

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Question
     - Answer
     - Before the next step
   * - Enough water?
     - Yes
     - Agree on what happens when the mine closes
   * - Can people drink it, treated?
     - Not proved
     - Test the pH and the manganese on the pilot. Analyze what was never measured
   * - Can it irrigate?
     - Not raw
     - Measure the manganese after the first step
   * - Waste?
     - Open
     - Find a place for it, with the limits of the country
   * - Does it cover its costs?
     - Not at 500
     - A higher price, or a subsidy for the difference

At 571 for a cubic metre, the chance of a loss falls to 10 percent.

The study does not say yes. It says which five things to do first, and this is worth more than a good result on paper.

Your own mine
-------------

The script below does these steps with your files:
``python study_mine_water.py samples.csv --wet-months 5 6 7 --costs costs.csv --capacity 300 --load 0.6 0.85 1``. Without files, it uses the invented mine.

.. code-dropdown:: /../scripts/study_mine_water.py
   :language: python
   :title: View the script: study_mine_water.py

:ref:`guide-mine-water` explains each tool, its equations and its limits.

.. code-dropdown:: /../scripts/generate_example_mine_water.py
   :language: python
   :title: View the script of the figures on this page
