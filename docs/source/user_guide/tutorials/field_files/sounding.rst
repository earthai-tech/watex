.. _tutorial-field-files-sounding:

Sounding and WinSev model
=========================

Readings
--------

A ``.bin`` sounding and a ``.ws3`` file of WinSev give the same table:

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> table = wx.read_ves("SE1.bin")
   >>> winsev = wx.read_ves("SE1.ws3")
   >>> float((table["resistivity"] / winsev["resistivity"] - 1).abs().max()) < 0.001
   True

When MN grows, the team repeats some AB/2. The two values should be close:

.. code-block:: pycon

   >>> twice = table[table["ab2"].duplicated(keep=False)]
   >>> twice.pivot(index="ab2", columns="mn2", values="resistivity").round(1)
   mn2   0.5    2.0    10.0
   ab2
   15.0  76.0   81.2    NaN
   20.0  77.9   85.1    NaN
   50.0   NaN  154.0  159.1
   60.0   NaN  174.2  175.5

The curves are 1 to 9 percent apart. This is usual near the surface, because M and N stand on different ground. Above 20 percent, look for a wrong MN in the notebook.

Layers
------

.. code-block:: pycon

   >>> ves = wx.VerticalSounding(n_layers=3).fit(table)
   >>> print(ves.summary())
   Vertical electrical sounding
     resistivity  418.3, 68.72, 950.9 ohm.m
     thickness    2.002, 19.69 m
     depth        2.002, 21.7 m
     misfit       1.487 %
     ohmic_area   6089 ohm.m2
     ohmic_ratio  0.1687
     (layer 1: 95% interval 377 to 464 ohm.m, 1.85 to 2.17 m thick)
     (layer 2: 95% interval 61.9 to 76.3 ohm.m, 16.7 to 23.2 m thick)
     (layer 3: 95% interval 602 to 1500 ohm.m)

.. figure:: /images/tutorials/field_files/sounding.png
   :alt: Sounding curve on a linear AB/2 axis and a logarithmic resistivity axis, with the layers of WATex and of WinSev.
   :align: center
   :width: 90%

   The segments of the curve have their own MN. At the right, the model of WATex and the one that WinSev saved in its file.

The file of WinSev also holds the model that the operator accepted:

.. code-block:: pycon

   >>> print(winsev.attrs["log"][-1])
   The file also has a model of WinSev: 420 ohm.m over 2 m, 70 ohm.m over 20 m, 1100 ohm.m below.

Both models say the same: a thin dry cover, about 20 m of conductive weathered rock, then a hard rock. The depth of the rock is the useful number for the driller, and WATex adds its doubt: the second
layer is 17 to 23 m thick, so the rock is at 19 to 25 m.

The sounding describes flat layers. Over a fracture it shows the thickness of the weathered zone, but not the fracture itself. This comes from the profiles and from :doc:`the map <map>`.
