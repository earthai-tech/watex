.. _guide-sp-resistivity:

SP: use the resistivity of the ground
=====================================

The voltage of a source depends on the ground that it crosses. Under a conductive soil, a strong
source gives a weak and wide curve, which looks like a deep one. This page measures the error, and
corrects it with an :ref:`ERT section <guide-ert>` of the same line. All the data are
simulated, so the right answer is known.

A soil that hides the flow
--------------------------

The ground is a rock of 400 ohm.m under 6 m of soil with 40 ohm.m. Water leaves at 70 m and
arrives at 165 m, both 18 m deep. :func:`~watex.forward.source_response` gives the voltage on the
ground for a current in each cell of the mesh:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> from watex.forward import source_response
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=48)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(400)
   >>> rho[mesh.box(depth=(0, 6))] = 40
   >>> x = np.arange(0, 236, 5.0)
   >>> response = source_response(mesh, rho, x)
   >>> leaves = mesh.box(x=(67, 73), depth=(15, 21))
   >>> arrives = mesh.box(x=(162, 168), depth=(15, 21))
   >>> voltage = response[:, arrives].mean(axis=1)
   >>> voltage = 0.3 * (voltage - response[:, leaves].mean(axis=1))
   >>> noise = np.random.default_rng(0).normal(0, 1, x.size)
   >>> line = pd.DataFrame({"station": x, "potential": voltage + noise})

The current is 0.3 mA for each metre across the line. The electrical survey of the same line gives
the resistivity:

.. code-block:: pycon

   >>> field = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   >>> ert = wx.ERT().fit(field)

One value or a section
----------------------

Fit the same voltages three times: with the resistivity of the soil, with that of the rock,
then with the section:

.. code-block:: pycon

   >>> choices = {"soil, 40": 40, "rock, 400": 400, "section": ert}
   >>> flows = {
   ...     name: wx.SPSection().fit(line, resistivity=ground)
   ...     for name, ground in choices.items()
   ... }
   >>> for name, flow in flows.items():
   ...     print(name, f"misfit {flow.misfit_:.1f} mV")
   ...     table = flow.zones_.sort_values("x").round(1)
   ...     print(table.to_string(index=False, header=False))
   soil, 40 misfit 2.0 mV
    leaves  66.8 36.8 -2.4
   arrives 168.8 37.4  2.3
   rock, 400 misfit 2.0 mV
    leaves  66.8 36.8 -0.2
   arrives 168.8 37.4  0.2
   section misfit 2.0 mV
    leaves  57.8 20.2 -0.4
   arrives 179.0 19.8  0.4

The misfit is the same three times, so the voltages do not choose. The results are very
different. With one value, the zones are 37 m deep, twice the truth, and the current is
ten times larger with the soil than with the rock. With the section, the depth is close to the 18 m
of the truth and the current close to 0.3 mA/m.

.. figure:: /images/user_guide/sp_with_ert.png
   :alt: The zones of flow with one resistivity, then with the ERT section.
   :align: center
   :width: 90%

   Top: the rock has one resistivity, and the zones are too deep. Bottom: with the ERT section,
   they are near their true depth of 18 m.

The gain has a price on the positions. The section puts the zones about 13 m from the truth, and the
uniform ground about 4 m. Trust the profile for the place, and the section for the depth and the
strength.

.. note::

   Both lines must have the same origin. ``SPSection`` stops when a station is outside the section,
   but it cannot see an error of 20 m between the two.

What to write in the report
---------------------------

The sign of a zone and its place are the most certain. The depth is
less certain: here it was within 2 m with a section, and twice too large without one. A current is not a flow of water: to go from one to the
other, a pumping test or a tracer is needed. If the zones agree with a conductive place of the ERT
section, you have two independent reasons to drill there.

.. code-dropdown:: /../scripts/generate_user_guide_sp_with_resistivity.py
   :language: python
   :title: View the script of the figure on this page
