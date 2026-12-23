.. _tutorial-mxs-mixture:

Groups and measured K together
==============================

The second half of MXS compares the groups with the pumping tests. A group whose layers always gave the same class can lend this class to its layers without a test.

Similarity
----------

Take the layers with a K, and count their classes in each group:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> logs, k = wx.datasets.load_hongliu(return_X_y=True)
   >>> classes = wx.permeability_classes(k)
   >>> model = wx.MXS(n_groups=3, min_agreement=0, random_state=0).fit(logs, classes)
   >>> model.counts_
   group   1   2   3
   class
   K1     80  96  27
   K2     42  18  13
   K3     92   0  14
   >>> model.similarity_.round(2)
   group     1     2     3
   class
   K1     0.37  0.84  0.50
   K2     0.20  0.16  0.24
   K3     0.43  0.00  0.26

``similarity_`` is :eq:`eq-mxs-similarity`: the share of each class among the measured layers of a group.

.. figure:: /images/tutorials/mxs/mixture.png
   :alt: Table of the classes in each group, and number of layers for each label.
   :align: center
   :width: 100%

   A: each column is a group, and adds up to 100 percent. B: the labels that the model learns, in the colors of the classes and of the groups.

- **Group 2** follows K1: 84 percent of its measured layers are in this class, and none in K3. The shallow and thick layers that were pumped are often not very permeable.
- **Group 1** holds K1 and K3 in almost equal parts. Knowing that a layer is deep and thin does not say if it is permeable.
- **Group 3**, the coal, takes the class of the section around it, so it has all three.

Mixed labels
------------

MXS keeps each measured class, and gives the label of its group to each other layer:

.. code-block:: pycon

   >>> pd.Series(model.labels_).value_counts()
   1*      408
   K12*    255
   K1      203
   K3      106
   K13*    103
   K2       73
   Name: count, dtype: int64

``K12*`` reads "group 2, similar to K1", because K1 has more than half of the group (``threshold=0.5``). ``1*`` is group 1, which is similar to no class. No measured value is lost or changed: the 382 known layers keep K1, K2 or K3.

Risk
----

The paper adds a simple idea for the engineer. If a layer has the label ``K12*`` and you expect K1 from it, the risk of being wrong is what is missing from the similarity:

.. math::

   e_{\mathrm{risk}} = 1 - P(K_1 \mid \text{group } 2) = 1 - 0.84 = 0.16

So a layer of group 2 without a test has about one chance in six not to be in K1. In group 1, the best class has a risk of 0.57, and the group cannot be used to decide.

Agreement
---------

``agreement_`` sums up the table in one number, from 0 for chance to 1 when each group holds one class:

.. code-block:: pycon

   >>> round(float(model.agreement_), 2)
   0.24
   >>> model.fit_log_[-1]
   'The groups agree with the known classes at 24% (0% is chance).'

With 0.24, the groups help a little, thanks to group 2. By default, :class:`~watex.MXS` asks for 0.4 before it learns from the groups. Below, it learns from the measured layers only, and says so. The two ways are used in this tutorial:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - Use
   * - ``min_agreement=0``
     - To follow the paper, and to give a label to all the layers
   * - ``min_agreement=0.4``, the default
     - To predict a class of K for a decision

:ref:`The chapter on permeability <guide-permeability>` shows with simulations how much the groups help when the rocks are more different than here.

Next: :ref:`tutorial-mxs-prediction`.
