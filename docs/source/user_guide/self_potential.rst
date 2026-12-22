.. _guide-self-potential:

Follow the water with natural voltages
======================================

The other electrical methods send a current and look at the rock. The
self-potential (:term:`SP`) sends nothing. Water that moves through the ground
drags electric charges with it, and two electrodes and a voltmeter measure the
result. It is the only method of this guide that reacts to the movement of the
water, and not only to its presence.

One source and its depth
------------------------

:class:`~watex.SelfPotential` describes the profile with a few simple bodies. The
example is a sphere at 90 m and 15 m deep, with a slow drift of the electrodes
along the line and some noise:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> rng = np.random.default_rng(3)
   >>> x = np.arange(0, 301, 5.0)
   >>> sphere = -60 * (1 + ((x - 90) / 15) ** 2) ** -1.5
   >>> measured = sphere + 0.03 * x + rng.normal(0, 1.5, x.size)
   >>> line = pd.DataFrame(
   ...     {"station": x, "potential": measured.round(1)}
   ... )
   >>> sp = wx.SelfPotential().fit(line)
   >>> print(sp.summary())
   Self-potential
     n_sources  1
     position   90.57 m
     depth      14.99 m
     peak       -59.34 mV
     misfit     1.456 mV
     (note: Several shapes explain source 1 almost as well: sphere at 15.0 m, horizontal cylinder at 11.1 m.)

.. figure:: /images/user_guide/sp_one_source.png
   :alt: A negative anomaly of 60 mV at 90 m, with its model and the drift.
   :align: center
   :width: 85%

   The measurements, the model and the drift that was removed.

The position is right within 1 m, and the depth too. But read the note: a
horizontal cylinder explains the profile almost as well, and it is nearer to the
surface. ``alternatives_`` compares the shapes:

.. code-block:: pycon

   >>> table = sp.alternatives_[["shape", "depth", "misfit"]]
   >>> print(table.round(1).to_string(index=False))
                 shape  depth  misfit
                sphere   15.0     1.5
   horizontal cylinder   11.1     1.6
     vertical cylinder    6.5     2.2

A profile cannot choose between the first two. What you know of the place can: a
horizontal cylinder is a flow along a channel or a fracture that the line
crosses. In this case, set ``shape="horizontal cylinder"``.

Where the water leaves and arrives
----------------------------------

A leak and a spring are not spheres. :class:`~watex.SPSection` looks for the
places of a section where a current starts, which is where the flow begins, stops
or changes. It needs the resistivity of the ground: a number, or better the
:ref:`ERT <guide-ert>` of the same line. :ref:`guide-sp-resistivity` shows the difference.

.. code-block:: pycon

   >>> rng = np.random.default_rng(3)
   >>> leaves = np.log(np.hypot(x - 80, 15))
   >>> arrives = np.log(np.hypot(x - 200, 18))
   >>> measured = 25 * (leaves - arrives) + rng.normal(0, 1, x.size)
   >>> line = pd.DataFrame(
   ...     {"station": x, "potential": measured.round(1)}
   ... )
   >>> flow = wx.SPSection().fit(line, resistivity=100)
   >>> flow.zones_.round(1)
        water      x  depth  current
   0  arrives  199.5   13.7      0.7
   1   leaves   80.2   11.0     -0.7

.. figure:: /images/user_guide/sp_water_flow.png
   :alt: A profile over a section with a blue zone at 80 m and a red one at 200 m.
   :align: center
   :width: 90%

   Water leaves at 80 m and arrives at 200 m. The triangles are the strongest
   points of the two zones.

The positions are good. The depths are 11 and 14 m, for sources that were put at
15 and 18 m: with this method, a depth is an order of size. The currents are
equal and opposite, as they should be when the same water leaves and arrives.

.. warning::

   The sign is the usual one for fresh water: positive where the water arrives.
   It is not certain, and it can change with very acid water. Pipes, fences and
   ore make voltages that are often larger than those of the water. Note them in
   the field.

Go further
----------

.. toctree::
   :maxdepth: 1

   sp_field_line
   sp_with_resistivity

.. code-dropdown:: /../scripts/generate_user_guide_self_potential.py
   :language: python
   :title: View the script of the figures on this page
