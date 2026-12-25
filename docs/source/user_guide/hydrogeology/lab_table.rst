.. _guide-lab-table:

Water quality: Check the table of the laboratory
================================================

A mean, a test or a map is only as good as the table under it. Before any calculation, :class:`~watex.LabCheck` reads the table as a
careful colleague would. It looks for these things:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - What it finds
     - What it usually means
   * - Negative values
     - The instrument saw less than in its blank, or a ``<`` became a ``-``
   * - Negative values larger than the limit
     - The real error is larger than the notice says, often because of the blank
   * - Zeros
     - "Less than the limit", without saying which limit
   * - Values under the limit of the method
     - The laboratory wrote a number that its method cannot give
   * - A constant ratio between two columns
     - One of them was calculated from the other, not measured
   * - Two measurements of the same thing that disagree
     - A typing error, or two samples that were exchanged. A conductivity is also compared with the resistivity of the same probe
   * - Laboratory batches that differ
     - A change of method or of calibration, or different places

A survey with some traps
------------------------

The file :download:`lagoon.csv <data/lagoon.csv>` is invented: 24 samples around a lagoon, analysed in May and in June. The conductivity was measured in
the field (``EC probe``) and again in the laboratory (``EC``). The laboratory gives the range of its method for cadmium: from 0.02 mg/L.

.. code-block:: pycon

   >>> import watex as wx
   >>> check = wx.LabCheck(limits={"Cd": 0.02}, batch="batch").fit(
   ...     "lagoon.csv"
   ... )
   >>> print(check.problems_[["problem", "quantity", "samples"]])
                            problem    quantity  samples
   0                negative values          Cd        6
   1  under the limit of the method          Cd       16
   2                 constant ratio          Cl       24
   3      two measurements disagree  EC (µS/cm)        2
   4      laboratory batches differ          Fe       24
   >>> print(check.problems_["detail"][3])
   EC probe (µS/cm) and EC (µS/cm) are both the conductivity, and differ by more than 20% in 2 samples: L7, L16.

``fit_log_`` holds all these sentences, ready for a letter to the laboratory. The figure shows what each column is worth:

.. code-block:: python

   ax = check.plot()

.. figure:: /images/user_guide/lab_check.png
   :width: 85%
   :align: center
   :alt: One bar for each quantity. Cadmium has 2 measured values, and sodium and chloride have a mark.

   Only two samples of cadmium were measured. The black marks show sodium and chloride, which always have the same ratio.

What to do with each answer
---------------------------

- **Cadmium.** The table does not say that the water is safe. The limit of drinking water is 0.003 mg/L (WHO), and this method starts at 0.02 mg/L. Another
  method is needed.
- **Sodium.** It adds nothing to chloride. Do not use it in an ionic balance or in a ratio of sodium to chloride before the laboratory
  has answered.
- **Conductivity.** The probe says 186 at L7 and the laboratory 1939: a digit was lost. Correct it in the field book, not in the results.
- **Iron.** May and June differ. If each batch comes from its own place, this may be real. If not, ask for a few samples to be analysed again.

Why not write zero?
-------------------

Many tables replace a negative content, or one under the limit, by zero. This false zero has three costs:

- It says that the metal is absent, when the method only did not see it. With a limit of 0.02 mg/L for cadmium, the water can hold six
  times the limit of drinking water and still be written as zero.
- It pulls the mean down, and nobody can correct it later.
- A zero has no logarithm, so ratios, factors and many figures lose these samples.

Write ``<0.02`` instead. The limit is the start of the range in the notice of the method. Then look at the negative values. If they go far
below ``-0.02``, the errors are larger than the notice says, and WATex proposes a safer limit.

You can still conclude when even this limit is far under the limit of drinking water. If a method can only give ``<5 µg/L`` of lead, the water is
under the 10 µg/L of the WHO.

WATex never says that a laboratory is wrong. It says what to ask.

Go on with the clean table
--------------------------

``table_`` is your table, where the values that the method cannot give are written ``<0.02``. The other tools read it as it is. Doubtful columns stay,
and ``summary_`` marks them.

.. code-block:: pycon

   >>> print(check.table_["Cd"].head(3).tolist())
   ['<0.02', '<0.02', '<0.02']
   >>> summary = check.summary_
   >>> print(summary.loc[summary["doubtful"], "quantity"].tolist())
   ['Na', 'Cl']

Next, compare your groups (:ref:`guide-small-groups`), look for sea water (:ref:`guide-sea-mixing`), or estimate a metal from your probe
(:ref:`guide-field-estimate`).

How sure is it?
---------------

On simulated surveys of 10, 20 and 40 samples, a calculated column was always found. Two real analyses with 5 percent of error were never taken for
a calculation, and with 3 percent in 0 to 5 surveys of 100.

A very precise laboratory needs care: sea water keeps the ratios of its ions, and with 1 percent of error this can look like a calculation. Then
give the error of the laboratory: ``LabCheck(error=0.01)``.

.. code-dropdown:: /../scripts/generate_user_guide_lab_table.py
   :language: python
   :title: View the script of the figures on this page
