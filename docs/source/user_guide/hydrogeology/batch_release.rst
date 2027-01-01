.. _guide-batch-release:

Water of a mine: Release each batch
===================================

A treatment that works for months can fail in one night: the adsorbent is full, the chlorine is finished. So the treated water waits in a tank until its analysis is known.
:class:`~watex.BatchRelease` applies the same rule to each batch:

.. code-block:: pycon

   >>> import watex as wx
   >>> mine = wx.simulate_mine_water()
   >>> gate = wx.BatchRelease(["e_coli", "turbidity", "ph", "chlorine", "arsenic"])
   >>> gate = gate.fit(mine.batches)
   >>> print(gate.released_, gate.held_, gate.rejected_)
   351 8 6
   >>> stopped = gate.table_[gate.table_["decision"] != "release"]
   >>> print(stopped.head(8).to_string(index=False))
        batch decision                                           reason
   2026-01-16   reject                          e_coli 6, chlorine 0.05
   2026-03-25   reject                                    arsenic 0.014
   2026-04-21   reject                                    chlorine 0.05
   2026-04-24     hold                                       no arsenic
   2026-06-02     hold                                       no arsenic
   2026-06-07     hold turbidity 0.82 is close to its limit, no arsenic
   2026-06-14     hold                                       no arsenic
   2026-06-21     hold             turbidity 0.96 is close to its limit

.. figure:: /images/user_guide/batch_release.png
   :alt: The batches that were held or rejected, with their reason.
   :align: center
   :width: 95%

   What stopped the batches of a year. Three rejected batches have arsenic: the adsorbent was not changed in time.

Three decisions
---------------

.. list-table::
   :header-rows: 1
   :widths: 16 46 38

   * - Decision
     - When
     - What to do
   * - ``release``
     - Every needed value is known, and far enough from its limit
     - Distribute
   * - ``hold``
     - A value is missing, is above 80 % of its limit, or its detection limit is above the limit
     - Measure again. Keep the water in the tank
   * - ``reject``
     - One value is outside its range, even if others are missing
     - Treat again, and find the cause

**A missing value never means a good one.** A plant without a result must not distribute, and this is the rule that protects the most when the laboratory is far
away. ``"<0.02"`` for the arsenic is a missing value too, because the limit is 0.01.

What one year proves
--------------------

Ninety good days in a row are a good sign. They do not prove that all the days are good:

.. math::
   :label: eq-batch-worst

   p_{worst} = 1 - \left( 1 - \gamma \right)^{1/n}

With :math:`\gamma = 0.95` and :math:`n = 90`, up to 3.3 percent of the batches can still be bad, which is 12 days in a year. ``worst_`` gives this number, also when some batches were bad (the limit
of Clopper and Pearson):

.. code-block:: pycon

   >>> print(round(100 * gate.worst_, 1), gate.in_a_row_)
   3.3 72

To prove less than 1 percent, 299 good batches are needed. So the analysis of each batch does not stop after a good trial.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 30 24 46

   * - Option
     - Default
     - When to change it
   * - ``needed``
     - germs, turbidity, pH, chlorine
     - Add each substance that the raw water has above its limit
   * - ``ranges``
     - 1 NTU, pH 6.5 to 8.5, chlorine 0.2 to 5 mg/L, WHO
     - The values of your authority: ``{"chlorine": (0.3, 2)}``
   * - ``margin``
     - 0.8
     - ``1.0`` to hold nothing that is under its limit

Limits of the method
--------------------

- Counting germs takes a day. If the tank cannot wait, the chlorine and the turbidity are measured first, and your authority must agree on this rule.
- The sample must represent its tank. Mix before you take it.
- After the tank, the pipes and the cans can bring germs back. Measure the chlorine at the tap too.

In a terminal, use :ref:`watex batches <cli-batches>`.
