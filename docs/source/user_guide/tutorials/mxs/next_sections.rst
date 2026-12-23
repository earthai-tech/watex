.. _tutorial-mxs-next:

Next sections to pump
=====================

The hydrogeologist pumped H502 from 197 to 370 m, and found K2. Must the team stop there, or go deeper? This is the question of the paper, and the model can now answer it with a risk.

Prediction in H502
------------------

H502 has a test, so this is the good case of :doc:`the previous page <prediction>`. The model learns from all the measured layers, and predicts each layer of the borehole:

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> layers = wx.datasets.load_hongliu()
   >>> logs, k = wx.datasets.load_hongliu(return_X_y=True)
   >>> model = wx.MXS(random_state=0).fit(logs, wx.permeability_classes(k))
   >>> here = layers["borehole"] == "H502"
   >>> column = layers.loc[here, ["depth_top", "depth_bottom", "strata", "k"]].assign(
   ...     predicted=model.predict(logs[here]),
   ...     risk=model.predict_risk(logs[here]).round(2),
   ... )
   >>> below = column[column["depth_top"] > 369]
   >>> below["predicted"].value_counts()
   predicted
   K2    152
   Name: count, dtype: int64

All the layers below the test are in K2, as the pumped section. The paper reaches the same conclusion at this borehole: a similar aquifer continues below the depth of the first test.

Choice of the sections
----------------------

A prediction for a layer of coal or a thin mudstone is of no use to a driller. Keep the sandstones of more than 8 m, and sort them by risk:

.. code-block:: pycon

   >>> thick = below["depth_bottom"] - below["depth_top"] > 8
   >>> sandstone = below["strata"].str.contains("sandstone")
   >>> targets = below[thick & sandstone].drop(columns="k")
   >>> targets.sort_values("risk").round({"depth_top": 0, "depth_bottom": 0})
        depth_top  depth_bottom                    strata predicted  risk
   731      399.0         410.0  coarse-grained sandstone        K2  0.11
   742      444.0         454.0  coarse-grained sandstone        K2  0.13
   755      480.0         490.0    fine-grained sandstone        K2  0.19
   761      507.0         526.0  coarse-grained sandstone        K2  0.22
   862      693.0         721.0  coarse-grained sandstone        K2  0.31
   860      682.0         693.0  coarse-grained sandstone        K2  0.33

.. figure:: /images/tutorials/mxs/decision.png
   :alt: Column of borehole H502 with its rocks, groups, pumped sections, risk, and the sandstones to pump next.
   :align: center
   :width: 95%

   Green: risk below 0.2. Dark blue at the right: the sandstones that pass this limit.

The risk grows with depth, as it should: the further a layer is from the test, the less the test says about it. Below 530 m, among the coal seams, it often passes 0.4.

Proposal for the team
---------------------

.. list-table::
   :header-rows: 1
   :widths: 8 22 14 56

   * - Order
     - Section
     - Risk
     - Reason
   * - 1
     - 399 to 410 m
     - 0.11
     - Coarse sandstone, 11 m thick, the nearest to the test
   * - 2
     - 444 to 454 m
     - 0.13
     - Coarse sandstone, 10 m thick
   * - 3
     - 480 to 490 m
     - 0.19
     - Fine sandstone, just under the limit
   * - Later
     - 507 to 526 m
     - 0.22
     - The thickest one above 600 m; decide after the first three

What to expect from them:

- **K2, from 0.01 to 0.07 m/d.** The three tests of H502 fall from 0.054 to 0.031 m/d with depth, so expect the lower half of the class.
- **No better aquifer.** The model does not announce K3 below the test. If the aim is more water, a deeper test in H502 is not the best use of the money. If the aim is to know the water around the coal seams, these three tests are worth it.
- **A limit of 0.2 for the risk.** It was right for all the 81 layers of the test, at this mine. Measure it again on your own data.

After each new test, add its K to the table and fit the model again. The risk of the layers around it falls.

Work at your own site
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Moment
     - What to do
   * - Before the campaign
     - Use the same calibrated tools in all the boreholes
   * - In each borehole
     - Pump at least one section, even a short one
   * - With the table
     - Name the groups with the cores, then read ``agreement_``
   * - Before a decision
     - Hide the deepest layers and check that a low risk means a right class
   * - For a borehole without a test
     - Read :func:`~watex.validate_boreholes`, and do not use the classes if it is near the simple guess

This script does all these steps with your table: one row for each layer, with ``borehole``, ``depth_top``, ``depth_bottom``, the logs, and ``k`` where it was measured.
Run ``python study_mxs.py layers.csv --borehole B7``. Without a file, it does the study of H502.

.. code-dropdown:: /../scripts/study_mxs.py
   :language: python
   :title: View the script: study_mxs.py

.. code-dropdown:: /../scripts/generate_tutorial_mxs.py
   :language: python
   :title: View the script of all the figures of this tutorial

Summary
-------

- 382 layers have a K, but they come from 22 pumped sections. Count the sections, not the layers.
- The groups found the coal alone, and one group follows the least permeable class.
- The scores of the paper are reproduced, from 87 to 93 percent.
- The prediction is useful in a borehole that has a test, and its risk shows where to believe it.
- In H502, three sandstones are ready for the next tests.
