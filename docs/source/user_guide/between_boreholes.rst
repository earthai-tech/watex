.. _guide-between-boreholes:

Find where the water flows between boreholes
============================================

A pumping test tells how easily water flows, but as one mean value around the borehole. An
electrical section shows all the ground, but not its :term:`hydraulic conductivity`.
:class:`~watex.HydraulicSection` joins them: the section gives the shapes, and the pumping
tests give the values.

What you need
-------------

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

Join them
---------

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

The law of your site
--------------------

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

Salt water
----------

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

.. code-dropdown:: /../scripts/generate_user_guide_between_boreholes.py
   :language: python
   :title: View the script of the figure on this page
