.. _guide-mine-water:

Water of a mine
===============

A mine that goes below the water table must pump water every day, often for years. Around it, villages can lack water. Can this water be used? The answer
needs seven numbers, and a wrong one is enough to make the project fail.

.. list-table::
   :header-rows: 1
   :widths: 46 24 30

   * - Question
     - Tool
     - What you need
   * - How much water will come, this year and when the pit is deeper?
     - :class:`~watex.PitInflow`
     - The pit, the conductivity, the recharge
   * - Which value must the treatment be built for?
     - :class:`~watex.WaterSource`
     - Samples of the two seasons
   * - Is the water good for people, crops or cattle?
     - ``WaterQuality.uses``
     - The same analyses
   * - Which treatments, one after the other?
     - :class:`~watex.TreatmentTrain`
     - The raw water, and later a pilot
   * - Can the water of today leave the plant?
     - :class:`~watex.BatchRelease`
     - The analyses of each batch
   * - Who gets the water, and what goes back to nature?
     - :class:`~watex.WaterShares`, :class:`~watex.IrrigationPlan`
     - The flow of each day, the needs
   * - Does the service cover its costs?
     - :class:`~watex.ServiceCost`
     - Prices, costs and their ranges

None of them learns from data. They are laws of physics and statistics that you can check by hand, which is what a health authority will ask.

The pages below use one invented mine, whose true water is known. The same tools work for any difficult water, such as a river under a town or a salty
borehole:

.. code-block:: pycon

   >>> import watex as wx
   >>> mine = wx.simulate_mine_water()
   >>> [table for table in mine._fields]
   ['samples', 'flow', 'batches', 'truth']
   >>> len(mine.samples), len(mine.flow), len(mine.batches)
   (13, 365, 365)

:ref:`example-mine-water` joins all of them, from the pit to the price of a cubic metre.

.. warning::

   No result of WATex says that people can drink a water. It says what is missing, what is too high and what is not proved. The decision belongs to a
   laboratory and to your health authority.

.. toctree::
   :maxdepth: 1

   pit_inflow
   water_source
   treatment_train
   batch_release
   water_shares
   service_cost
