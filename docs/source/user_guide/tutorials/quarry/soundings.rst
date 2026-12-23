.. _tutorial-quarry-soundings:

Cover above the rock
====================

A quarry pays for each metre of soft ground that it removes. The soundings measure it at three places: on the high of the map, on its side and outside.

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> models = {}
   >>> for name, layers in (("SE1", 2), ("SE2", 3), ("SE3", 3)):
   ...     models[name] = wx.VerticalSounding(n_layers=layers).fit(f"{name}.bin")
   >>> for name, model in models.items():
   ...     print(f"{name}: rock at {model.depth_[-1]:.1f} m, misfit {model.misfit_:.1f} %")
   SE1: rock at 2.4 m, misfit 4.1 %
   SE2: rock at 10.4 m, misfit 1.1 %
   SE3: rock at 26.7 m, misfit 1.9 %

.. figure:: /images/tutorials/quarry/soundings.png
   :alt: Columns of the ground under SE1, SE2 and SE3, with the rock at 2, 10 and 27 m.
   :align: center
   :width: 80%

   The rock goes down from SE1 to SE3. At SE1 the cover is too thin to separate its two parts, so two layers are enough.

Look at the doubt too:

.. code-block:: pycon

   >>> print(models["SE2"].summary())
   Vertical electrical sounding
     resistivity  347.4, 69.94, 5864 ohm.m
     thickness    3.519, 6.837 m
     depth        3.519, 10.36 m
     misfit       1.093 %
     ohmic_area   4293 ohm.m2
     ohmic_ratio  0.06637
     (layer 1: 95% interval 315 to 383 ohm.m, 2.67 to 4.64 m thick)
     (layer 2: 95% interval 24.7 to 198 ohm.m, 2.22 to 21.1 m thick)
     (layer 3: 95% interval 1960 to 17500 ohm.m)
     (note: This is a file of a Syscal resistivity meter. The thickness of layer 2 is uncertain by more than a factor 2. The data only fix thickness / resistivity = 0.0978 S.)

The curve of SE2 fixes the thickness of the wet layer divided by its resistivity, not each of them. With the limits of the summary, the rock can lie anywhere from about 5 m to 25 m.
Drill one short hole at SE2 to fix it.
