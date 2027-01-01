.. _guide-treatment-train:

Water of a mine: Several treatments in a row
============================================

``WaterQuality.treatment()`` judges one treatment for one substance. The water of a mine has several problems at once, and often needs two or three steps
for one of them. :class:`~watex.TreatmentTrain` follows each substance from the raw water to the tank:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> raw = pd.DataFrame({"site": ["Pit"], "As (µg/L)": [60], "e_coli": [40]})
   >>> for steps in (
   ...     ["activated alumina", "chlorination"],
   ...     ["coagulation and filtration", "activated alumina", "chlorination"],
   ... ):
   ...     train = wx.TreatmentTrain(steps).fit(raw)
   ...     line = train.table_.set_index("substance").loc["arsenic"]
   ...     print(f"{line['treated']:.4f} {line['chance']:.2f} {train.status_[0]}")
   0.0075 0.78 not enough
   0.0050 1.00 enough

One adsorption brings 60 µg/L of arsenic to about 8, which looks good, and it still misses the limit of 10 in one draw of five. With a
coagulation before it, all the draws pass.

Theory
------

Each step :math:`j` removes a part :math:`R_j` of what arrives, and a good plant does not go below a value :math:`c_j`:

.. math::
   :label: eq-treatment-train

   C_j = \max \left[ C_{j-1} \left( 1 - R_j \right),\ \min \left( C_{j-1},\, c_j \right) \right]

The removals come from the annex 5 of the drinking water guidelines of the World Health Organization. It writes "more than 50" or "more than 80 percent". WATex draws
each removal between 50 and 80, or between 80 and 95. The upper ends are a choice of WATex, and a careful one. ``chance`` is the part of 2000 draws that
ends under the limit.

A step with a ``recovery`` :math:`\rho` keeps only a part of the water. What it takes out does not disappear, it leaves in the waste:

.. math::
   :label: eq-treatment-waste

   C_{waste} = \frac{C_{j-1} - \rho\, C_j}{1 - \rho}

Three answers
-------------

- ``"yes"``: the limit is reached in 90 percent of the draws or more.
- ``"no"``: it is not.
- ``"to test"``: the step acts, but the sources give no number. This is the case of iron in an aeration, or of the pH in a limestone filter. WATex does
  not invent a number.

Let WATex choose
----------------

``propose`` tries all the trains of a few steps, and sorts them. Less work for the operator comes first when two trains are as good:

.. code-block:: pycon

   >>> found = wx.TreatmentTrain.propose(raw, show=3)
   >>> print(found[["steps", "chance", "effort"]].round(2).to_string())
                                                              steps  chance  effort
   0  coagulation and filtration + activated alumina + chlorination     1.0       5
   1     coagulation and filtration + anion exchange + chlorination     1.0       6
   2    coagulation and filtration + reverse osmosis + chlorination     1.0       6

``scale="home"`` keeps what a family can use, ``"plant"`` adds what needs a trained team.

With a pilot
------------

A pilot is a small copy of the plant that treats the real water for some weeks. Its removals replace those of the books. Here is the difficult water of
the invented mine, with the values to plan for, and a pilot of its first two steps:

.. code-block:: pycon

   >>> mine = wx.simulate_mine_water()
   >>> source = wx.WaterSource(wet_months=[5, 6, 7, 10, 11]).fit(mine.samples)
   >>> pilot = {
   ...     "aeration and filtration": {"iron": (80, 95)},
   ...     "coagulation and filtration": {
   ...         "turbidity": (98.8, 99.7), "lead": (50, 80), "iron": (50, 80),
   ...     },
   ... }
   >>> train = wx.TreatmentTrain(
   ...     [
   ...         "aeration and filtration",
   ...         "coagulation and filtration",
   ...         "reverse osmosis",
   ...         "limestone filter",
   ...         "chlorination",
   ...     ],
   ...     removals=pilot,
   ...     recovery={"reverse osmosis": 0.75},
   ... ).fit(source)
   >>> columns = ["substance", "raw", "treated", "high", "limit", "enough"]
   >>> table = train.table_[columns].set_index("substance")
   >>> names = ["arsenic", "iron", "manganese", "lead", "nitrate", "turbidity", "ph"]
   >>> print(table.loc[names].round(4).to_string())
                   raw  treated     high  limit   enough
   substance
   arsenic      0.0629   0.0050   0.0050   0.01      yes
   iron         2.0232   0.0830   0.1582   0.30      yes
   manganese    0.5187   0.0643   0.0995   0.08  to test
   lead         0.0109   0.0038   0.0053   0.01      yes
   nitrate     58.7329  13.0000  13.0000  50.00      yes
   turbidity  267.3114   2.0424   3.0877   4.00      yes
   ph           6.2037   6.2037   6.2037   6.50  to test

.. figure:: /images/user_guide/treatment_train.png
   :alt: Each substance divided by its limit, after each step.
   :align: center
   :width: 95%

   Each substance divided by its limit, from the raw water to the tank. A flat line is a step that does nothing for it.

The pH and the manganese wait for a test: the sources say that these steps act on them, without a number. The train also says what it costs in water:

.. code-block:: pycon

   >>> print(train.recovery_)
   0.75
   >>> print(train.waste_[["step", "part", "arsenic", "nitrate"]].round(3).to_string())
                 step  part  arsenic  nitrate
   0  reverse osmosis  0.25    0.073  195.931

A quarter of the water leaves with more nitrate and arsenic than it had. Do not put it back in the river before you know
:ref:`what the river can take <guide-water-shares>`.

What WATex checks in the order
------------------------------

- A disinfection is not counted in a water above 5 NTU that no step clears. Germs hide behind the grains.
- A disinfection that is not the last step is announced, because germs can come back.
- Iron, manganese and mud clog an adsorbent, a resin or a membrane. WATex asks for a filtration before them.

.. code-block:: pycon

   >>> wrong = wx.TreatmentTrain(["reverse osmosis", "chlorination"]).fit(source)
   >>> for note in wrong.fit_log_:
   ...     print("-", note)
   - Iron, manganese, turbidity will clog 'reverse osmosis'. Put a filtration before it.
   - The water is too cloudy for 'chlorination': filter it first. Its effect is not counted.
   - No step of WATex removes lead. Measure it on a pilot, and give it with `removals`.
   - A reverse osmosis rejects a large part of the water. Give its `recovery` to know how much.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Option
     - Default
     - When to change it
   * - ``removals``
     - WHO
     - As soon as you have a pilot, or for a treatment that WATex does not know
   * - ``recovery``
     - 1, unknown for reverse osmosis
     - For each step that wastes water
   * - ``use``
     - ``"drinking"``
     - ``"irrigation"`` or ``"livestock"``
   * - ``confidence``
     - 0.9
     - The chance that you ask for
   * - ``propose(most=)``
     - 4
     - Steps before the disinfection

Limits of the method
--------------------

- The steps are independent here. In a real water, silica or phosphate can take the place of the arsenic on an adsorbent.
- The form of the arsenic matters. As(III) passes through most treatments, and must be oxidized first. Ask the laboratory for both forms.
- It is a reason to build a pilot, never a proof.

In a terminal, use :ref:`watex treatment-train <cli-treatment-train>`.
