.. _guide-line-design:

Choice of the array for a target
================================

You look for a fracture, a dike or a body of ore, and you have one day. Which array sees it, and how long does it take?
:class:`~watex.LineDesign` answers before you leave. It draws some grounds with your target, measures them with the noise
of your place, inverts each line, and counts how often the section shows the target.

Compare the arrays
------------------

Say what you look for: its resistivity, that of the rock around it, its depth and its width.

.. code-block:: pycon

   >>> import watex as wx
   >>> design = wx.LineDesign(
   ...     60, 800, top=12, width=10, length=155, random_state=0
   ... )
   >>> design.fit().best_
   'dipole_dipole, 5 m'
   >>> columns = ["measurements", "minutes", "weakest", "seen", "found"]
   >>> design.plans_[columns].round(1)
                       measurements  minutes  weakest   seen  found
   plan
   wenner, 5 m                  155     15.5    471.5    0.0    0.8
   schlumberger, 5 m            354     35.4     69.5    0.0    0.8
   dipole_dipole, 5 m           378     37.8      4.8  100.0    0.4
   gradient, 5 m                528     52.8    116.9  100.0    0.5

``found`` is the resistivity of the target on the section, divided by that of the ground beside it. The true value is
0.08. Wenner gives 0.8: on the section, nobody would notice it.

.. figure:: /images/user_guide/line_design.png
   :alt: How often four arrays see a target under 4 m and under 12 m, with the time of each.
   :align: center
   :width: 100%

   Left, a zone 15 m wide under 4 m: all the arrays see it, and Wenner is the quickest. Right, a zone 10 m wide under 12 m:
   only two arrays see it. ``design.plot()`` draws it.

How it chooses
--------------

- The target is **seen** if its place differs from the ground beside it by a factor of 1.5 or more. ``factor`` changes it.
- The best plan is the **quickest** one that sees the target in 80 % of the grounds.
- ``false`` says how often the same place looks like a target when there is none.
- If no plan is good enough, ``fit_log_`` says so. Then try a longer line, more current, or another spacing.

Your instrument and your place
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Option
     - Default
     - Where to find it
   * - ``current``
     - 200 mA
     - The current that your instrument could send in a similar ground
   * - ``noise``
     - 0.1 mV
     - The change of the voltage when you repeat a measurement. Use more near a town or a power line
   * - ``channels``
     - 1
     - Voltages that your instrument reads at once
   * - ``seconds``
     - 6 s
     - Time of one injection with its stacks
   * - ``cover``
     - none
     - Thickness and resistivity of the soil, such as ``(4, 30)`` for 4 m of clay
   * - ``spacings``
     - 5 m
     - Several distances to compare, such as ``(5, 10)``

Take the plan to the field
--------------------------

``to_sequence`` writes the list of the measurements, with the numbers of the electrodes and their places:

.. code-block:: python

   design.to_sequence("plan.csv")
   design.to_sequence("other.csv", plan="gradient, 5 m")

Change its columns to the format of your instrument. WATex does not write the files of a given maker yet.

How good is the advice?
-----------------------

We invented 24 targets, from 2 to 17 m deep, with different rocks, soils and noises. WATex gave its advice from five grounds. Then each
plan met 12 new grounds, whose natural changes were two times stronger:

- It advised a plan as good for 22 targets. This plan then showed the target in 95 % of the new grounds on average, and in 80 %
  or more for 20 of the 22.
- All the plans that it called good showed the target in 95 % of the new grounds, and those that it called poor in 25 %.
- Without a target, the same place looked like one in 2.6 % of the grounds.

These grounds are simulated too. The advice was not yet compared with lines measured in the field.

.. warning::

   The simulated ground has one long target that the line crosses at a right angle. The real ground is less simple, so this is
   the best case. A plan that fails here will fail in the field. A plan that works here can still fail.

An array made only for your target
----------------------------------

Some published programs choose each measurement one by one. We tried it on 20 simulated grounds: in the same time in the field as
the dipole-dipole array, the error near the target was only 2 to 6 % smaller. So WATex compares the usual arrays, which
all the instruments know.

.. code-dropdown:: /../scripts/generate_user_guide_line_design.py
   :language: python
   :title: View the script of the figure on this page

.. code-dropdown:: /../scripts/check_line_design.py
   :language: python
   :title: View the script of the check
