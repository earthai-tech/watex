.. _tutorial-chaling-line:

One line in detail
==================

Start with the best line, and understand it completely before you calculate the others. This page inverts G3010, reads
its section with the electrical properties of the site, and compares it with the section of the survey report.

What to expect
--------------

The survey report gives the usual resistivity of each material:

.. list-table::
   :header-rows: 1
   :widths: 40 25 35

   * - Material
     - Resistivity (ohm.m)
     - On a section
   * - Waste with leachate
     - less than 100
     - blue and green
   * - Silty shale and siltstone
     - several hundred
     - orange and red
   * - Plastic membrane under the waste
     - several thousand and more
     - too thin to be seen alone

So **100 ohm.m** is a good limit between the waste and the rock. A leak lets the leachate enter the rock, which then becomes conductive.

Inversion
---------

.. code-block:: pycon

   >>> import watex as wx
   >>> ert = wx.ERT(max_iter=20).fit("3010_RES2D.dat")
   >>> ert.summary()
   Electrical resistivity tomography
     misfit      4.914 %
     abs_error   4.579 %
     n_data      570
     n_doubtful  5
     n_iter      11

.. code-block:: python

   ert.plot("all")

.. figure:: /images/tutorials/chaling/g3010.png
   :alt: Measured, calculated and model sections of G3010.
   :align: center
   :width: 100%

   Line G3010. Top: the measurements. Middle: what the section gives. Bottom: the section, with the real depths.

How to read it
--------------

- **0 to 50 m, resistive from the surface:** the edge of the landfill, without waste.
- **50 to 290 m, blue and green:** the waste, 15 to 27 m thick by the limit of 100 ohm.m.
- **Below, orange and red:** the shale.

The misfit is a few percent, but the measurements repeat within 0.3 percent (:doc:`survey_files`). The difference is not
noise. The ground changes across the line too, and a 2D section can't describe this. Misfits
of 4 to 10 percent are normal on a landfill.

How deep the line sees
----------------------

The longest array is 285 m, but the conductive waste holds the current near the surface. ``coverage`` tells how much the measurements depend on
each block, 1 for the best one:

.. code-block:: pycon

   >>> table = ert.section_
   >>> middle = table[table["x"].between(100, 200)]
   >>> middle.groupby("depth")["coverage"].median().round(4)
   depth
   0.662500     0.4560
   2.156040     0.1846
   4.029537     0.1055
   6.379651     0.0654
   9.327634     0.0857
   13.025584    0.0525
   17.664292    0.0094
   23.483088    0.0013
   30.782186    0.0003
   39.938174    0.0001
   51.423446    0.0001
   65.830570    0.0000
   78.590347    0.0001
   Name: coverage, dtype: float64

At 23 m the line sees about a hundred times less than near the surface, and at 40 m more than a thousand times less. **The waste is well known, its base is known, and the rock 15 m below it is almost
a guess.** A leak is a change in this rock. This is the main difficulty of the study.

The section of the report
-------------------------

The survey report has a section of the same line, made with Res2dinv. On it, the team drew the base of the waste and a possible leakage zone.

Both programs find the same waste, the same base near 20 m, and the same rise of the rock near 150 m. They differ below the base: Res2dinv
has a less resistive window near 130 m, and WATex does not. Where the coverage is so low, two programs can both fit the data and disagree.
:doc:`certainty` asks the data which one is right.

Next: :doc:`all_lines`.
