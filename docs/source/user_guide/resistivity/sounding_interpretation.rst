.. _guide-sounding-interpretation:

VES: Interpretation of a sounding
=================================

An inversion gives numbers. A driller asks other questions: how deep is the rock, how sure is this depth, what is the ground
above it, and is the water protected? This page goes from the readings to these answers, in the order of a program for soundings
such as IX1D: choose the layers, remove the spikes, look at the equivalent models, compare with a smooth model, then name the ground.

Automatic number of layers
--------------------------

With ``n_layers="auto"``, WATex adds layers one at a time, and stops when one more does not help:

.. code-block:: pycon

   >>> import watex as wx
   >>> data = wx.datasets.load_boundiali(sounding="SE4")
   >>> ves = wx.VerticalSounding(n_layers="auto").fit(data)
   >>> ves.choice_.round(1)
             misfit  score  chosen
   n_layers
   1           21.0  587.0   False
   2           15.2  316.9   False
   3            2.3   24.7    True
   4            2.3   31.6   False

The score is the Bayesian information criterion:

.. math::
   :label: eq-sounding-score

   S = \chi^2 + (2n - 1) \ln N

where :math:`\chi^2` is the misfit of :eq:`eq-sounding-misfit`, :math:`n` the number of layers and :math:`N` the number of readings.
A layer adds two numbers to find, so it must lower the misfit enough to pay for them. The fourth layer does not. The choice depends on ``error``:
with a value that is too small, WATex explains the noise with layers that do not exist.

Spikes
------

One bad reading can move the rock by many metres. Here the reading at AB/2 = 36 m is multiplied by 2.5, as a bad contact can do:

.. code-block:: pycon

   >>> field = data.copy()
   >>> field.loc[20, "resistivity"] *= 2.5
   >>> for robust in (False, True):
   ...     model = wx.VerticalSounding(robust=robust).fit(field)
   ...     rock, misfit = model.depth_[-1], model.misfit_
   ...     print(f"robust={robust}: rock at {rock:.0f} m, misfit {misfit:.1f} %")
   robust=False: rock at 26 m, misfit 15.7 %
   robust=True: rock at 30 m, misfit 2.3 %
   >>> print(model.fit_log_[0])
   The measurement at AB/2 = 36 m is far from the model and counts less. Check it.

.. figure:: /images/user_guide/sounding_spike.png
   :alt: The same sounding with a spike, without and with the option robust.
   :align: center
   :width: 95%

   Left: the usual inversion bends towards the spike. Right: with ``robust=True``, the spike is an empty circle and the model
   passes through the other points.

``weights_`` holds the weight of each reading: 1 for a normal one, near 0 for a spike. On a clean curve, ``robust`` changes nothing. It does not
replace the look at the curve: when several neighbours are wrong together, they look like a layer. To remove a reading yourself, use
:class:`~watex.DataProcessor` (:ref:`guide-processing`).

Equivalent models
-----------------

Several grounds give the same curve. ``equivalents`` looks for other layers whose misfit is at most 20 percent larger than the best
one, which is also the limit of IX1D:

.. code-block:: pycon

   >>> models = ves.equivalents()
   >>> rock = models["thickness_1"] + models["thickness_2"]
   >>> print(f"rock from {rock.min():.0f} to {rock.max():.0f} m")
   rock from 28 to 33 m
   >>> rho = models["resistivity_3"]
   >>> print(f"its resistivity from {rho.min():.0f} to {rho.max():.0f} ohm.m")
   its resistivity from 501 to 2876 ohm.m

The depth of the rock hardly moves, but its resistivity can be 500 or 2900 ohm.m. Write the depth in the report, and not the
resistivity of the rock.

.. figure:: /images/user_guide/sounding_models.png
   :alt: The equivalent models, the smooth model and the conductance of sounding SE4.
   :align: center
   :width: 100%

   Left: the layers (orange) and 30 equivalent models (green). They agree on the depth of the rock and not on its resistivity. Middle: the smooth
   model finds the same three parts without being told. Right: the conductance of the cover, which almost stops growing in the rock.

Smooth model
------------

The layers have sharp limits because you asked for layers. ``smooth`` makes no such choice: it takes many thin layers and finds the smoothest
ground that explains the readings within ``error``. A low or a high that is also in this model comes from the data:

.. code-block:: pycon

   >>> smooth = ves.smooth()
   >>> deep = smooth[smooth["top"].between(20, 50)]
   >>> deep["resistivity"].is_monotonic_increasing
   True

The rise is slow, from 20 to 50 m, where the layers have one limit at 30 m. The sounding sees that the ground becomes resistive there. It cannot
tell whether it does so at once or little by little.

Known layers
------------

When a borehole gives a value, keep it with ``fixed``. The others adapt to it. The names are those of ``to_frame()``:

.. code-block:: pycon

   >>> known = {"thickness_1": 0.8, "resistivity_3": 1500}
   >>> model = wx.VerticalSounding(fixed=known).fit(data)
   >>> model.depth_.round(1), round(model.misfit_, 1)
   (array([ 0.8, 31.2]), 2.3)

The misfit stays at 2.3 percent, so the readings accept these values. A misfit that grows would say that the borehole and the sounding do not see the
same ground.

Ground of each layer
--------------------

``interpret`` names the layers, gives the interval of the depths, and says what the sounding cannot tell:

.. code-block:: pycon

   >>> found = ves.interpret()
   >>> print(found)
   Interpretation of a sounding, type H
     1. 0 m to 0.833 m: Soil, 124 ohm.m
     2. 0.833 m to 30.1 m: Clay, 34.8 ohm.m, poor prospect
     3. 30.1 m and below: Slightly weathered rock, 936 ohm.m, moderate prospect
     - The rock starts at 30.1 m, between 25.5 and 35.5 m.
     - The cover has a conductance of 0.85 S: good protection from the surface.
     - Layer 3 can also be: fractured rock, fresh rock.

.. figure:: /images/user_guide/sounding_ground.png
   :alt: Sounding SE4 with its curve, its equivalent models and the column of the ground.
   :align: center
   :width: 100%

   ``found.plot()`` puts the curve, the models and the ground side by side. The black bar is the 95 percent interval of the depth of the rock.

The last line matters most. The rock can be fractured, slightly weathered or fresh, because its interval covers the three. Only a longer AB or the
drilling will decide.

The limits between the grounds come from boreholes in the hard rock of south-western Nigeria:

.. list-table::
   :header-rows: 1
   :widths: 30 24 24 22

   * - Place
     - Resistivity (ohm.m)
     - Ground
     - Prospect
   * - Weathered ground
     - 0 to 50
     - Clay
     - poor
   * -
     - 50 to 150
     - Sand and clay
     - moderate
   * -
     - 150 to 400
     - Sand and gravel
     - good
   * -
     - above 400
     - Hardpan or dry ground
     - poor
   * - Rock
     - below 600
     - Fractured rock
     - good
   * -
     - 600 to 1800
     - Slightly weathered rock
     - moderate
   * -
     - above 1800
     - Fresh rock
     - negligible

.. paper:: Akanbi (2018)
   :doi: 10.1007/s13201-018-0731-9

   Akanbi, O. A. (2018). Hydrogeological characterisation and prospect of basement aquifers of Ibarapa region, southwestern Nigeria.
   *Applied Water Science*, **8**, 89.

WATex calls the first layer a soil when it is less than 3 m thick, and the last one a rock when it is more resistive than the layer above.
Your region can have other limits. Give your own, from boreholes nearby:

.. code-block:: pycon

   >>> own = {"clay": (5, 40), "weathered rock": (40, 300), "granite": (300, 9000)}
   >>> list(ves.interpret(own).layers["ground"])
   ['weathered rock', 'clay', 'granite']

Protection of the water
-----------------------

Clay slows what comes from the surface. The conductance of the cover, :math:`S = \sum h_i / \rho_i`, grows with its thickness and with its clay.
``conductance`` holds it, and ``protection`` compares it with the usual classes: poor under 0.1 S, weak to 0.2, moderate to 0.7, good to 5, very good to 10, and
excellent above.

.. code-block:: pycon

   >>> round(found.conductance, 2), found.protection
   (0.85, 'good')

.. paper:: Henriet (1976)
   :doi: 10.1111/j.1365-2478.1976.tb00931.x

   Henriet, J. P. (1976). Direct applications of the Dar Zarrouk parameters in ground water surveys. *Geophysical Prospecting*, **24**, 344-353.
   The classes used here were modified by Oladapo, M. I., Mohammed, M. Z., Adeoye, O. O., Adetola, B. A. (2004), *Journal of Mining and Geology*,
   **40**, 41-48.

.. warning::

   A resistivity is not a rock. Clay, salt water and a wet sand can have the same value, and these names are only the most usual ones. The protection does not
   see a crack or an old well that crosses the clay. Confirm both with a borehole.

.. code-dropdown:: /../scripts/generate_user_guide_sounding_interpretation.py
   :language: python
   :title: View the script of the figures on this page
