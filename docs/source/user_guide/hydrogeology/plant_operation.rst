.. _guide-plant-operation:

Water treatment: Product, stock and review
==========================================

A dose in mg/L does not open a pump. :class:`~watex.DosePlan` turns it into kilograms, litres of solution and days of stock.
:class:`~watex.AdviceReview` then compares some weeks of advice with what the operator did.

From the dose to the pump
-------------------------

Three waters need 12.7, 27.4 and 60 mg/L of alum, in a plant that takes 200 m3/h. The tank of the pump has 100 g/L, and the store has 5 tonnes, at
400 for each kilogram:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.DosePlan("alum", solution=100, stock=5000, price=400)
   >>> plan = plan.fit([12.7, 27.4, 60], flow=200, alkalinity=[54, 42, 35])
   >>> print(plan.to_frame().drop(columns="flow").round(1).to_string())
      dose  kg_per_hour   pump  cost_per_m3  alkalinity_left  lime
   0  12.7          2.5   25.4          5.1             47.6   0.0
   1  27.4          5.5   54.8         11.0             28.2   0.0
   2  60.0         12.0  120.0         24.0              4.7  11.3
   >>> print(round(plan.stock_days_), round(plan.stock_days_worst_))
   31 17

``pump`` is in litres per hour. The stock lasts 31 days at the mean use, but only 17 in a long flood: order before the second number, not the first.
``fit`` also takes the table of :meth:`DoseAdvisor.advise <watex.DoseAdvisor.advise>`.

The alkalinity
~~~~~~~~~~~~~~

A coagulant makes acid, and the alkalinity of the water takes it. In a flood the dose is high and the alkalinity is low, so the pH can fall just when
the water is the worst. The third water keeps 4.7 mg/L, and WATex gives the hydrated lime that brings it back to 20 mg/L.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Product, as pure salt
     - Alkalinity used by 1 mg (mg of CaCO3)
   * - Alum, with 14 molecules of water
     - 0.50
   * - Ferric chloride
     - 0.92
   * - Ferric sulfate
     - 0.75

These numbers come from the chemical equations. Polyaluminium chloride uses less, and each seller has another one: choose ``"other"``, and ask. Try the
lime in a jar test, because it also changes the best dose.

.. note::

   Many products are sold as a solution, or with another quantity of water. The dose and the price must speak of the same thing.

Was the advice better than the operator?
----------------------------------------

Run the advice for some weeks beside the operator, without following it. Here the model learned on six months of an invented plant, and the review
looks at the next six:

.. code-block:: pycon

   >>> plant = wx.simulate_plant(365, faults=False)
   >>> old = plant.jars["date"] < "2026-11-01"
   >>> advisor = wx.DoseAdvisor(features=["ph"]).fit(plant.jars[old])
   >>> later = plant.records[plant.records["date"] >= "2026-11-01"]
   >>> review = wx.AdviceReview().fit(
   ...     advisor.advise(later), later, plant.jars[~old]
   ... )
   >>> print(review.comparison_.round(2).to_string())
             error   bias  too_low
   advice     4.94   0.23     0.06
   operator  44.95  37.26     0.17
   >>> print(round(review.product_), round(review.covered_, 2))
   -38 0.79

.. figure:: /images/user_guide/advice_review.png
   :alt: Advised dose, applied dose and jar tests of six months.
   :align: center
   :width: 95%

   The operator keeps the dose of a flood after the flood. The advice falls with the turbidity, and the jar tests follow it.

The advice would use 38 percent less product. This number alone proves nothing: less product is good only if the water stays clear. So read it with
``too_low``, the part of the doses more than 15 percent below the best one. This operator is invented too, and a good one does better.

The range held 79 percent of the tests, and not 90, because the model was never updated in six months. When the last 20 tests are too often outside,
``aging_`` becomes True. The answer is :meth:`DoseAdvisor.update <watex.DoseAdvisor.update>`.

Options and limits
------------------

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Option
     - Default
     - When to change it
   * - ``DosePlan(keep_alkalinity=)``
     - 20 mg/L
     - More, if the pipes corrode or the pH is hard to hold
   * - ``AdviceReview(within=)``
     - ``"3h"``
     - ``"1D"`` for a plant that writes one value a day
   * - ``AdviceReview.fit(jars)``
     - none
     - Always. Without jar tests, nobody knows who was right

- The jar tests of the review must be new ones. With the tests that the model learned, the advice looks too good.
- ``DosePlan`` calculates the alkalinity, not the pH. Measure the pH.

.. code-dropdown:: /../scripts/generate_user_guide_plant_operation.py
   :language: python
   :title: View the script of the figures on this page
