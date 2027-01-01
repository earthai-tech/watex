.. _guide-water-shares:

Water of a mine: Share it, and irrigate
=======================================

The mine pumps 700 m3 in a day. The village drinks 50, a field takes 100. Where is the rest, and what does it contain? :class:`~watex.WaterShares` closes the balance for each
day, with the uses in the order of their importance:

.. code-block:: pycon

   >>> import watex as wx
   >>> mine = wx.simulate_mine_water()
   >>> shares = wx.WaterShares(
   ...     {"drinking": 50, "irrigation": 100, "industry": 450},
   ...     recovery={"drinking": 0.75},
   ... ).fit(mine.flow)
   >>> print(shares.shares_.round(2).to_string(index=False))
          use  asks   gets  served
     drinking  50.0  50.00    1.00
   irrigation 100.0 100.00    1.00
     industry 450.0 440.45    0.74
   >>> print(round(shares.released_), round(shares.waste_, 1))
   126 16.7

``served`` is the part of the days with all the water that a use asks for. The village always has it, because it is the first. The industry does not.

.. figure:: /images/user_guide/water_shares.png
   :alt: Water of each day, for each use, for the wastes and for the river.
   :align: center
   :width: 95%

   One year. Every cubic metre is somewhere: uses, waste of the treatment, and what goes back to nature.

What goes back to nature
------------------------

A treatment does not destroy the arsenic, it moves it. What the village does not drink is in the waste. If it goes with the released water,
``quality`` gives the new concentration from the balance of the mass:

.. math::
   :label: eq-water-shares

   C_{out} = \frac{C_{raw} \sum Q - \sum_i C_i \sum Q_i}{\sum Q_{waste} + \sum Q_{rest}}

.. code-block:: pycon

   >>> clean = {"drinking": {"arsenic": 0.005}}
   >>> print(shares.quality({"arsenic": 0.06}, clean).round(3).to_string(index=False))
   substance  raw  released  ratio
     arsenic 0.06     0.082  1.364

Compare this with the limits for a discharge in your country: WATex does not have them. ``WaterQuality().fit(...).uses({"arsenic": 0.1})`` then adds this
use to the others. See :ref:`guide-water-uses`.

Irrigate a field
----------------

:class:`~watex.IrrigationPlan` checks the area, the salt and the metals. Here 100 m3 go each day to 2 hectares of maize:

.. code-block:: pycon

   >>> source = wx.WaterSource(wet_months=[5, 6, 7, 10, 11], use="irrigation")
   >>> source = source.fit(mine.samples)
   >>> plan = wx.IrrigationPlan(100, area=2, crop="maize").fit(source)
   >>> print(round(plan.depth_), round(plan.enough_, 1), plan.status_)
   1825 1.3 above a limit
   >>> columns = ["substance", "value", "limit", "adjusted", "status"]
   >>> print(plan.table_[columns].round(3).to_string(index=False))
   substance  value  limit  adjusted           status
     arsenic  0.063   0.10     0.055  above the limit
     cadmium  0.004   0.01     0.005 within the limit
    fluoride  0.531   1.00     0.548 within the limit
        iron  2.023   5.00     2.740 within the limit
        lead  0.011   5.00     2.740 within the limit
   manganese  0.519   0.20     0.110  above the limit

.. figure:: /images/user_guide/irrigation_plan.png
   :alt: Each metal divided by its usual limit, with the lower limit for this quantity of water.
   :align: center
   :width: 95%

   The usual limits suppose 1000 mm of water in a year. This field receives more, so its limits are lower.

Two problems appear. The flow is enough for 1.3 hectares, not 2. And the water brings more metals than the soil should receive. Irrigate only
when it does not rain:

.. code-block:: pycon

   >>> dry = wx.IrrigationPlan(100, area=2, days=150, crop="maize").fit(source)
   >>> print(round(dry.depth_), dry.status_)
   750 above a limit
   >>> print(dry.table_.loc[dry.table_["status"] == "above the limit", "substance"].tolist())
   ['manganese']

The manganese stays above its limit: it needs a treatment too, or a crop that accepts it.

Theory of the irrigation
~~~~~~~~~~~~~~~~~~~~~~~~

The crop takes water and leaves the salt. Some water must go through the soil to wash it. The part to add, :math:`LR`, depends on the salt of the water,
:math:`EC_w`, and on the salt that the crop accepts, :math:`EC_e` (dS/m):

.. math::
   :label: eq-leaching

   LR = \frac{EC_w}{5\, EC_e - EC_w}, \qquad
   d = \frac{need}{efficiency\ \left( 1 - LR \right)}

The metals stay in the soil. In one year, 1 mg/L of a metal and a depth :math:`D` of water (mm) bring, in a soil of 20 cm and 1300 kg/m3:

.. math::
   :label: eq-soil-metals

   G = \frac{C\, D}{0.2 \times 1300} \quad \text{(mg/kg per year)}

The limits of the FAO hold for 1000 mm in a year. If :math:`D` is larger, WATex multiplies them by :math:`1000 / D`. Give the limit of your soil to know how many years
it has, starting from a clean one:

.. code-block:: pycon

   >>> soil = wx.IrrigationPlan(100, area=2, days=150, soil_limits={"arsenic": 20})
   >>> line = soil.fit(source).table_.set_index("substance").loc["arsenic"]
   >>> print(round(line["gain"], 2), round(line["years"]))
   0.18 110

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 34 18 48

   * - Option
     - Default
     - When to change it
   * - ``WaterShares(recovery=)``
     - 1
     - ``TreatmentTrain.recovery_`` gives it
   * - ``IrrigationPlan(need=)``
     - 5 mm/day
     - The need of your crop, less the rain
   * - ``days``
     - 365
     - The days without enough rain
   * - ``crop``, ``salt_limit``
     - none
     - ``IrrigationPlan.crops()`` lists the crops and their limit
   * - ``efficiency``
     - 0.7
     - 0.6 for furrows, 0.9 for drips

Limits of the methods
---------------------

- No water is stored from one day to the next. With a basin, more days are served.
- All the metal stays in the first 20 cm. In a sandy soil, a part goes down to the water table.
- The soil already has metals. Measure them before the first irrigation, and the crops after the first harvest.

In a terminal, use :ref:`watex irrigation <cli-irrigation>`.
