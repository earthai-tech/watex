.. _guide-field-estimate:

Water quality: Estimate a metal from the probe
==============================================

A probe gives the conductivity, the pH and the turbidity in a minute, and almost for free. A metal needs a laboratory. If both are related in your
area, a first campaign can teach :class:`~watex.FieldEstimator` this relation. It then estimates the metal where only the probe went, and helps
to choose where to send the next samples.

With twenty samples, almost any model seems to work on the samples that made it. This tool is therefore very simple, and tests itself strictly.

First campaign
--------------

Use the invented lagoon of :ref:`guide-lab-table`, after its check. A single typing error in the conductivity can ruin a relation.

.. code-block:: pycon

   >>> import watex as wx
   >>> check = wx.LabCheck(limits={"Cd": 0.02}, batch="batch").fit(
   ...     "lagoon.csv"
   ... )
   >>> rule = wx.FieldEstimator(
   ...     "Mn", predictors=["EC (µS/cm)", "pH", "turbidity"]
   ... ).fit(check.table_)
   >>> print(rule.formula_)
   Mn = 0.003867 * [EC (µS/cm)]^0.458
   >>> print(f"{rule.skill_:.2f}, p = {rule.p_value_:.3f}")
   0.64, p = 0.005
   >>> print(f"{rule.error_:.2f}")
   1.44

- ``formula_``: the relation, which you can use in a spreadsheet.
- ``skill_``: 1 is perfect, and 0 is no better than the usual value of manganese. Each sample was hidden before it was estimated.
- ``p_value_``: how often chance alone does as well.
- ``error_``: the usual error is a factor of 1.44, up or down.

.. code-block:: python

   ax = rule.plot()

.. figure:: /images/user_guide/field_estimate.png
   :width: 75%
   :align: center
   :alt: Manganese estimated against measured, one point with its interval for each sample, around the perfect line.

   Each sample, estimated without its own analysis. The bars hold about 9 values out of 10.

New places
----------

Give the probe values, with the same names. Always read the interval:

.. code-block:: pycon

   >>> value, low, high = rule.predict(
   ...     {"EC (µS/cm)": [300, 3000]}, return_interval=True
   ... )
   >>> for a, b, c in zip(value, low, high):
   ...     print(f"{a:.2f} mg/L, from {b:.2f} to {c:.2f}")
   0.05 mg/L, from 0.03 to 0.11
   0.15 mg/L, from 0.07 to 0.31

When there is no relation
-------------------------

Iron does not follow the probe here, and WATex says so. It chooses no predictor:

.. code-block:: pycon

   >>> iron = wx.FieldEstimator(
   ...     "Fe", predictors=["EC (µS/cm)", "pH", "turbidity"]
   ... ).fit(check.table_)
   >>> print(iron.predictors_, f"{iron.skill_:.2f}")
   [] -0.11

This answer is useful too: only the laboratory can give the iron of a new place.

What it can and cannot do
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Use it to
     - Do not use it to
   * - Choose where to send the next samples
     - Say that a water is safe to drink
   * - Give a first value where only the probe went
     - Replace the laboratory
   * - See which field measurement tells something
     - Prove the cause of a metal
   * - Work in the same area and the same season
     - Work in another area, or outside the values of the first campaign

On simulated surveys with one real relation, it was found in about 6 surveys of 10 with 12 samples, 9 of 10 with 20 samples, and nearly always with 40.
Without any relation, one was announced in 0 to 6 surveys of 100. When close stations look alike, this was 9 of 100 on average and 21
at worst: a few new analyses remain the best test.

Method of the calculation
-------------------------

The relation is a line between logarithms, with one or two predictors at most. Each sample is hidden in turn, and the choice of the predictors is made
again without it. The target is also shuffled 199 times, and a relation is kept only if under 5 percent of these false surveys do as well. If
the table has coordinates, the closest stations are hidden together, and the shuffled values keep the likeness of close stations.

.. code-dropdown:: /../scripts/generate_user_guide_lab_table.py
   :language: python
   :title: View the script of the figures on this page
