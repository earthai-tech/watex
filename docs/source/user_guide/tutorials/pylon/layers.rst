.. _tutorial-pylon-layers:

Layers under the pylons
=======================

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> p1 = wx.VerticalSounding(n_layers=3, array="wenner").fit("P1.bin")
   >>> p2 = wx.VerticalSounding(n_layers=3, array="wenner").fit("P2.bin")
   >>> print(p1.summary())
   Vertical electrical sounding
     resistivity  272, 1102, 56.86 ohm.m
     thickness    0.8737, 4.207 m
     depth        0.8737, 5.081 m
     misfit       2.461 %
     ohmic_area   nan ohm.m2
     ohmic_ratio  nan
     (layer 1: 95% interval 237 to 312 ohm.m, 0.617 to 1.24 m thick)
     (layer 2: 95% interval 729 to 1660 ohm.m, 2.65 to 6.67 m thick)
     (layer 3: 95% interval 44.4 to 72.7 ohm.m)
     (note: This is a file of a Syscal resistivity meter. No ohmic area: `search_depth` is 45 m but AB/2 goes from 0.75 to 37.5 m.)

At P1, a resistive layer lies between 1 and 5 m. This is dry gravel or a hard crust. Below it, the clay conducts well.

.. code-block:: pycon

   >>> p2.resistivity_.round(), p2.depth_.round(1), round(p2.misfit_, 1)
   (array([ 89.,  27., 816.]), array([1.3, 6.6]), 1.7)

At P2, the clay starts at 1.3 m, and the rock stops it near 6 m.

.. figure:: /images/tutorials/pylon/ground.png
   :alt: Columns of the ground at P1 and P2, with a rod of 12 m and a rod of 5 m.
   :align: center
   :width: 85%

   The layers, with the rod that the next page finds.

The names gravel, clay and rock come from the geologist who saw the pits. The resistivity alone does not give them.

Read the notes of the summary too. The thickness of the gravel is uncertain by more than a factor 2, because the data only fix its resistivity times its thickness. The page :doc:`season` shows what this changes for the rod.
