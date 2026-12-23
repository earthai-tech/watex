.. _tutorial-crossing-soundings:

Three soundings
===============

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> models = {}
   >>> for name in ("SE1", "SE2", "SE3"):
   ...     models[name] = wx.VerticalSounding(n_layers=3).fit(f"{name}.bin")
   >>> for name, ves in models.items():
   ...     rock, depth = ves.resistivity_[-1], ves.depth_[-1]
   ...     print(f"{name}: {rock:.0f} ohm.m below {depth:.0f} m, misfit {ves.misfit_:.1f} %")
   SE1: 245 ohm.m below 26 m, misfit 1.0 %
   SE2: 749 ohm.m below 19 m, misfit 1.6 %
   SE3: 2592 ohm.m below 13 m, misfit 1.7 %

.. figure:: /images/tutorials/crossing/layers.png
   :alt: Layers under SE1, SE2 and SE3. The deep layer has 245, 749 and 2592 ohm.m.
   :align: center
   :width: 75%

   The last layer makes the difference, not the first ones.

Read the last layer, because the borehole gets its water there:

- **SE3** has the most conductive ground near the surface, and the hardest rock at 13 m. The strong low of T2 is a pocket of clay. Clay holds water but does not give it.
- **SE2** has a thicker weathered zone, over a rock that is less hard.
- **SE1**, at the crossing, has the thickest weathered zone, and a rock at about 245 ohm.m. Fractures with water, or a deep weathering, give such values.

The doubt is small enough to keep this order:

.. code-block:: pycon

   >>> print(models["SE1"].summary())
   Vertical electrical sounding
     resistivity  493.7, 69.61, 244.7 ohm.m
     thickness    2.025, 24.08 m
     depth        2.025, 26.11 m
     misfit       0.9538 %
     ohmic_area   7371 ohm.m2
     ohmic_ratio  0.3293
     (layer 1: 95% interval 446 to 546 ohm.m, 1.88 to 2.18 m thick)
     (layer 2: 95% interval 63.3 to 76.5 ohm.m, 19.5 to 29.8 m thick)
     (layer 3: 95% interval 196 to 306 ohm.m)
     (note: This is a file of a Syscal resistivity meter.)

The interval of the last layer stays far from the rock of SE3. The weathered zone ends between 20 and 32 m.

.. admonition:: What a sounding cannot say

   It describes flat layers, and a fracture is not flat. It says that the rock conducts better at SE1. It does not give the depth of the fractures or the flow. Only the borehole does.
