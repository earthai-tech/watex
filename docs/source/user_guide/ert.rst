.. _guide-ert:

See a section of the ground
===========================

A fracture zone is narrow and nearly vertical. A profile sees it at one depth,
and a sounding supposes that it does not exist. Electrical resistivity
tomography (:term:`ERT`) uses many electrodes along a line, combines them in
hundreds of measurements, and gives a section with both the distance and the
depth.

To see what the method can and cannot do, start from a ground that you know. A
layer of 120 ohm.m covers a rock of 600 ohm.m, cut by a zone of 60 ohm.m from
70 to 85 m:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey(
   ...     "dipole_dipole", n_electrodes=32, spacing=5
   ... )
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(600)
   >>> rho[mesh.box(depth=(0, 4))] = 120
   >>> rho[mesh.box(x=(70, 85), depth=(4, 40))] = 60
   >>> ground = wx.Ground2D(mesh, rho)
   >>> line = ground.simulate(plan, noise=0.03, random_state=0)
   >>> line
   ElectricalSurvey(378 measurements, 32 electrodes from 0 to 155 m)

``line`` holds what an instrument would measure, with an error of 3 percent.
From here, a field file works in the same way: replace ``line`` by the path of a
Res2dinv file, a ``.WDA`` file or a table.

.. code-block:: pycon

   >>> ert = wx.ERT().fit(line)
   >>> print(ert.summary())
   Electrical resistivity tomography
     misfit      2.947 %
     abs_error   2.561 %
     n_data      378
     n_doubtful  6
     n_iter      7

.. figure:: /images/user_guide/ert_fracture_zone.png
   :alt: The simulated ground, the measured and calculated pseudosections and the section.
   :align: center
   :width: 95%

   From top to bottom: the ground, the measurements, what the section gives, and
   the section. The measured view is not the ground: the zone is hardly a zone
   there.

The section finds the top layer and the conductive zone, at its place and with
its width. The limits are gradual, because many sections explain the same data
and WATex keeps the smoothest one. Where you expect sharp limits, compare with
``ERT(style="blocky")``.

How far to trust a section
--------------------------

Three numbers judge the result. ``misfit_`` should come close to the error of
the measurements, here 3 percent. ``n_doubtful_`` counts the measurements that
do not fit the others, and that count less. ``coverage`` tells, for each block,
how much the data depend on it:

.. code-block:: pycon

   >>> section = ert.section_
   >>> zone = section["x"].between(70, 85)
   >>> for low, high in [(0, 4), (4, 10), (10, 18)]:
   ...     part = section[zone & section["depth"].between(low, high)]
   ...     rho, seen = part[["resistivity", "coverage"]].median()
   ...     print(f"{low}-{high} m: {rho:.0f} ohm.m, coverage {seen:.2f}")
   0-4 m: 136 ohm.m, coverage 0.59
   4-10 m: 80 ohm.m, coverage 0.14
   10-18 m: 81 ohm.m, coverage 0.03

The zone comes out at 80 ohm.m instead of 60, because the smoothing mixes it with
the rock on both sides. The coverage falls fast with the depth. At the bottom of
the figure, the section owes more to the smoothing than to the data.

Choose the views
----------------

``plot`` draws the section alone. Ask for one other view, for a list, or for
``"all"``:

.. code-block:: pycon

   >>> ax = ert.plot("misfit")
   >>> axes = ert.plot(["measured", "section"])
   >>> table = ert.section_[["x", "depth", "resistivity"]]
   >>> table.to_csv("section.csv", index=False)  # doctest: +SKIP

Use ``"misfit"`` first on a new line: bad measurements that share one electrode
appear as a diagonal. The table goes to a map or to another program.

On a slope, give the elevations with ``fit(..., topography="elevation.csv")``, a
table with the columns ``x`` and ``elevation``. The calculation then follows the
hill. ``plot(stations={"BH1": 120})`` writes the name of a borehole on the
ground surface.

.. warning::

   The calculation supposes that the ground does not change across the line. A
   zone that the line crosses at a sharp angle looks wider than it is, and an
   object beside the line can appear under it.

.. code-dropdown:: /../scripts/generate_user_guide_ert.py
   :language: python
   :title: View the script of the figure on this page
