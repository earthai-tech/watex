.. _guide-between-boreholes:

Hydraulic section between boreholes
===================================

A pumping test tells how easily water flows, but as one mean value around the borehole. An
electrical section shows all the ground, but not its :term:`hydraulic conductivity`.
:class:`~watex.HydraulicSection` joins them: the section gives the shapes, and the pumping
tests give the values.

Data to collect
---------------

- An :ref:`ERT <guide-ert>` or :ref:`IP <guide-ip>` section that passes by the boreholes.
- Two boreholes or more on the line, better three. Pump at one depth, and measure the
  drawdown at several depths in the other boreholes, once it is steady. Then pump at the
  next depth.

A file has one row for each drawdown, with ``pump_x``, ``pump_depth``, ``x``, ``depth``,
``flow`` and ``drawdown``. Here we simulate the tests, which is also a good way to plan
them. The sand between 3 and 9 m is cut by clay after 30 m:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=25, spacing=2.5)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> k = mesh.fill(3e-5)
   >>> k[mesh.box(depth=(3, 9))] = 3e-4
   >>> k[mesh.box(x=(30, 60), depth=(3, 9))] = 5e-5
   >>> k[mesh.box(depth=(9, np.inf))] = 1e-5
   >>> line = wx.Ground2D(mesh, 100 * (k / 1e-4) ** 0.4).simulate(
   ...     plan, random_state=0
   ... )
   >>> places = [
   ...     (x, depth)
   ...     for x in (17.5, 30, 42.5)
   ...     for depth in (2.5, 5, 7.5, 10, 12.5)
   ... ]
   >>> tests = wx.simulate_flow_tests(mesh, k, places, random_state=0)
   >>> len(tests)
   75

Join the section and the tests
------------------------------

.. code-block:: pycon

   >>> ert = wx.ERT().fit(line)
   >>> water = wx.HydraulicSection().fit(tests, guide=ert)
   >>> round(water.misfit_)
   5

.. figure:: /images/user_guide/hydraulic_section.png
   :alt: Two sections: the simulated ground, and the one found from the tests.
   :align: center
   :width: 90%

   Above, the simulated ground. Below, what WATex finds. The squares are the tested
   intervals. Only the part between the boreholes is drawn.

The sand and its end are at their place. In the middle of the sand, the values are about
twice the true one. ``section_`` has the value of each block, and ``law`` is what the
electrical section alone gives.

Law of the site
---------------

The method supposes that the hydraulic conductivity is a power of the electrical property.
It does not take the exponent from a book, because no published law holds everywhere. The
tests decide it, even its sign: sand is more resistive than clay, but a weathered rock can
be less resistive and more permeable than the fresh one. See ``exponent_``.

Read ``fit_log_`` after each fit. It says when:

- the tests cannot tell the sign of the law. The section can then be upside down, so
  compare it with the drill cuttings;
- the exponent is at its limit of 4 or -4. The electrical section shows less contrast than
  the ground, or it is too shallow to show the same layers. In the example above the zones
  are right, but on a short Wenner line the section came out upside down.

The best protection is an electrical section that goes well below the deepest tested
interval.

Effect of salt water
--------------------

Salt water lowers the resistivity and changes nothing in the flow. With an
:class:`~watex.IP` section, the :term:`normalized chargeability` is the guide instead,
because it depends on the clay much more than on the salt.

We simulated 10 grounds with three layers and a lens, first with fresh water, then with
salt water in a part of the line. The table gives the usual error of the hydraulic
conductivity between the boreholes, as a factor:

.. list-table::
   :header-rows: 1

   * - Guide
     - Fresh water
     - Salt water in a part
   * - None, pumping tests only
     - 3.3
     - 3.3
   * - ERT
     - 2.5
     - 3.4
   * - IP
     - 2.6
     - 2.7

With salt water, an ERT guide is no better than none, and an IP guide still helps.

.. warning::

   This method was checked with simulated grounds only. In a ground where the
   conductivity changes by more than 100 times between two zones, the error can reach a
   factor of 7. The tested intervals must be short: a borehole that is open over its whole
   depth gives one mean value, which :class:`~watex.PumpingTest` interprets.

File of the tests
-----------------

One row is one pump place and one observed place. The first rows of the example:

.. code-block:: pycon

   >>> tests.head(3).round(3)
      pump_x  pump_depth     x  depth  flow  drawdown
   0    17.5         2.5  30.0    2.5   1.0     0.100
   1    17.5         2.5  30.0    5.0   1.0     0.095
   2    17.5         2.5  30.0    7.5   1.0     0.098

The drawdowns are small, 10 cm for 1 m³/h, so the levels need a pressure sensor and not a tape. Fifteen intervals in three boreholes give
75 pairs, because only pairs in two different boreholes are used.

Equation of the method
----------------------

:eq:`eq-hydraulic-law` joins the two properties: a law for the whole line, and a change in each block that moves only as far as the
drawdowns ask. ``law`` is the result without this change, and ``conductivity`` the result with it:

.. code-block:: pycon

   >>> section = water.section_
   >>> zones = {"sand": (18, 29, 3.5, 8.5), "clay": (31, 42, 3.5, 8.5), "base": (18, 42, 9.5, 13)}
   >>> for name, (left, right, top, bottom) in zones.items():
   ...     zone = section[section["x"].between(left, right) & section["depth"].between(top, bottom)]
   ...     middle = zone[["law", "conductivity"]].median()
   ...     print(f"{name}: law {middle['law']:.0e}, section {middle['conductivity']:.0e} m/s")
   sand: law 4e-04, section 6e-04 m/s
   clay: law 3e-05, section 3e-05 m/s
   base: law 1e-05, section 8e-06 m/s
   >>> print(water.exponent_, water.fit_log_[-1])
   4.0 The exponent of the law is at its limit of 4: the electrical section shows less contrast than the ground, or not the same layers. The values are uncertain, and the section can even be upside down. Compare with the drill cuttings.

The true values are 3e-4, 5e-5 and 1e-5 m/s. The order is right, and the numbers are within a factor of about two. The exponent
is at its limit here, and the note asks for the drill cuttings. Do as it says: the cuttings of one borehole are enough to know
which layer is the permeable one.

Quality of the result
---------------------

``data_`` has the measured drawdown and that of the section, side by side:

.. code-block:: pycon

   >>> away = water.data_["predicted"] / water.data_["drawdown"] - 1
   >>> print(f"usual {100 * away.std():.0f} %, largest {100 * away.abs().max():.0f} %")
   usual 5 %, largest 13 %

.. figure:: /images/user_guide/hydraulic_check.png
   :alt: Measured against calculated drawdowns, and two profiles of the section.
   :align: center
   :width: 95%

   Left: each drawdown against that of the section. Middle and right: the section under 24 m, in the sand, and
   under 36 m, in the clay, with the simulated ground.

The error that was added is 5 percent, and the section explains the rest. If a pair is far from the line
on the left, check its packers first. The profiles show the limit of the method: the layers are at their depth, but their borders are smooth and the
best layer is too strong.

Number of boreholes
-------------------

Take the middle one away and fit again:

.. code-block:: pycon

   >>> ends = tests[tests["pump_x"].isin([17.5, 42.5]) & tests["x"].isin([17.5, 42.5])]
   >>> two = wx.HydraulicSection().fit(ends, guide=ert)
   >>> len(ends), two.exponent_
   (25, 3.25)
   >>> print(two.fit_log_[-1])
   The tests do not tell whether k rises or falls with the resistivity: both explain them nearly as well. Compare with the drill cuttings before using the section.

The misfit is as good, but now WATex cannot tell if the sand is the permeable layer or the clay. A small misfit does not
show that a section is right. The third borehole, or the cuttings of the first two, decide it.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - Option
     - Default
     - When to change it
   * - ``error``
     - 0.05
     - 0.1 or more with a tape, or when the level was not steady
   * - ``flow_unit``
     - ``"m3/h"``
     - Any of the flow units
   * - ``max_iter``
     - 15
     - WATex says that the section still changed
   * - ``fit(guide=)``
     - needed
     - An ``IP`` section where the water is salty
   * - ``fit(water_table=)``
     - 0
     - Always, when you know the depth of the water

Complete script for your data
-----------------------------

This script reads the electrical line and the tests, and writes the section and its checks:
``python study_hydraulic_section.py line.dat tests.csv --water-table 2``. Without files, it uses the ground of this page.

.. code-dropdown:: /../scripts/study_hydraulic_section.py
   :language: python
   :title: View the script: study_hydraulic_section.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   between_boreholes_plan

.. code-dropdown:: /../scripts/generate_user_guide_between_boreholes.py
   :language: python
   :title: View the script of the figure on this page
