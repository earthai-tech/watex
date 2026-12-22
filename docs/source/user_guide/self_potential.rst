.. _guide-self-potential:

Self-potential (SP)
===================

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

Several sources on one line
---------------------------

Water often moves at more than one place. ``n_sources="auto"`` adds a source only when it explains much more of the profile. Here a flow along a channel
at 210 m, 20 m deep, joins the sphere:

.. code-block:: pycon

   >>> def two_sources(noise, seed=1):
   ...     random = np.random.default_rng(seed)
   ...     channel = -35 * 20**2 / ((x - 210) ** 2 + 20**2)
   ...     total = sphere + channel + 0.03 * x + random.normal(0, noise, x.size)
   ...     return pd.DataFrame({"station": x, "potential": total})
   >>> both = wx.SelfPotential().fit(two_sources(noise=1.5))
   >>> columns = ["x", "x_error", "depth", "depth_error", "shape", "peak"]
   >>> both.sources_[columns].round(1)
          x  x_error  depth  depth_error                shape  peak
   0   90.5      0.5   15.0          0.4               sphere -61.4
   1  209.6      0.7   19.6          0.7  horizontal cylinder -36.1
   2  119.3      2.8    5.0          2.3               sphere  -5.2

.. figure:: /images/user_guide/sp_two_sources.png
   :alt: A profile with two sources, and what is left when one or all are removed.
   :align: center
   :width: 85%

   Above: the profile and its model. Below: what is left with one source only, and with all of them. The arrow shows the
   false source.

The first two are right. The third is false: nobody put a source at 119 m. A few noisy stations beside each other look like a small body. Two signs
give it away. Its depth is the spacing of the stations, the smallest that the line can show, and ``fit_log_`` says so. Its peak is only a few times the
noise. Before you believe such a source, measure this station and its neighbours again, or ask for the number that you trust:

.. code-block:: pycon

   >>> both.fit_log_[-1]
   'The depth of a source is the smallest one that these stations can show: their spacing. It can be less.'
   >>> sure = wx.SelfPotential(n_sources=2).fit(two_sources(noise=1.5))
   >>> sure.sources_[["x", "depth", "shape"]].round(1)
          x  depth                shape
   0   90.1   14.8               sphere
   1  209.8   19.4  horizontal cylinder

How much noise can it bear?
---------------------------

A quiet ground gives 1 mV of noise, and a village with power lines 10 mV or more. Try both on your target before the field work:

.. code-block:: pycon

   >>> for noise in (1, 5, 10):
   ...     found = [
   ...         wx.SelfPotential(n_sources=1).fit(
   ...             pd.DataFrame({"station": x, "potential": sphere + random.normal(0, noise, x.size)})
   ...         )
   ...         for random in map(np.random.default_rng, range(10))
   ...     ]
   ...     place = np.std([one.position_[0] - 90 for one in found])
   ...     depth = np.std([one.depth_[0] for one in found])
   ...     print(f"{noise:2} mV: place +/- {place:.1f} m, depth +/- {depth:.1f} m")
    1 mV: place +/- 0.2 m, depth +/- 1.1 m
    5 mV: place +/- 1.0 m, depth +/- 2.3 m
   10 mV: place +/- 2.1 m, depth +/- 2.4 m

The place stays good even in strong noise, because 60 mV is still well above it. The depth suffers more, and on top of it comes the doubt about the
shape. For drilling, use the place, and take the depth from an electrical section.

The current of a section
------------------------

:class:`~watex.SPSection` solves :eq:`eq-sp-source`: it looks for the currents that explain the potentials in a ground with a
known resistivity. The potential is the product of both, so a wrong resistivity gives a wrong current, at the same place:

.. code-block:: pycon

   >>> for resistivity in (50, 100, 200):
   ...     zones = wx.SPSection().fit(line, resistivity=resistivity).zones_
   ...     print(resistivity, zones[["water", "x", "depth", "current"]].round(1).to_numpy().tolist())
   50 [['arrives', 199.5, 13.7, 1.5], ['leaves', 80.2, 11.0, -1.4]]
   100 [['arrives', 199.5, 13.7, 0.7], ['leaves', 80.2, 11.0, -0.7]]
   200 [['arrives', 199.5, 13.7, 0.4], ['leaves', 80.2, 11.0, -0.4]]

``error`` changes more. It says how closely the section must follow the measurements:

.. code-block:: pycon

   >>> for error in (0.5, 2, 6):
   ...     flow = wx.SPSection(error=error).fit(line, resistivity=100)
   ...     print(error, flow.zones_[["water", "x", "depth"]].round(0).to_numpy().tolist())
   0.5 [['leaves', 84.0, 1.0], ['arrives', 203.0, 1.0], ['arrives', 186.0, 1.0], ['arrives', 174.0, 1.0], ['leaves', 5.0, 1.0]]
   2 [['arrives', 199.0, 14.0], ['leaves', 80.0, 11.0]]
   6 [['arrives', 197.0, 33.0], ['leaves', 84.0, 25.0]]

.. figure:: /images/user_guide/sp_error.png
   :alt: Three sections of the same profile with different errors.
   :align: center
   :width: 85%

   The same profile with an error of 0.5, 2 and 6 mV. The real noise is 1 mV.

With 0.5 mV, less than the real noise, the section invents small sources near the surface to follow each station. With 6 mV the zones sink and
spread. Measure ten stations twice, take the usual difference, and give it as ``error``. A little too large is better than too small.

All the options
---------------

.. list-table::
   :header-rows: 1
   :widths: 36 18 46

   * - Class and option
     - Default
     - When to change it
   * - ``SelfPotential(n_sources=)``
     - ``"auto"``
     - The number that you trust, to refuse a false small source
   * - ``SelfPotential(shape=)``
     - ``"auto"``
     - ``"horizontal cylinder"`` for a channel or a fracture across the line
   * - ``SelfPotential(max_depth=)``
     - half of the line
     - You know that the water is shallower
   * - ``SPSection(error=)``
     - 2 mV
     - The difference between two passes of your line
   * - ``SPSection(depth=)``
     - from the ERT
     - A deeper or a shallower section
   * - ``SPSection.fit(resistivity=)``
     - needed
     - A fitted ``ERT`` whenever you have one
   * - ``SPSection.plot(kind)``
     - ``"all"``
     - ``"profile"`` or ``"section"`` alone

A script for your own profile
-----------------------------

This script finds the sources, compares the shapes, and adds the section, with an electrical line if you have one:
``python study_sp.py profile.csv --ert line.dat --error 2``. Without a file, it uses the profile with two sources.

.. code-dropdown:: /../scripts/study_sp.py
   :language: python
   :title: View the script: study_sp.py

Go further
----------

.. toctree::
   :maxdepth: 1

   sp_field_line
   sp_with_resistivity

.. code-dropdown:: /../scripts/generate_user_guide_self_potential.py
   :language: python
   :title: View the script of the figures on this page
