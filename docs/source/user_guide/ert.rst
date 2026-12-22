.. _guide-ert:

Electrical resistivity tomography (ERT)
=======================================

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
``ERT(style="blocky")``. :ref:`guide-ert-settings` compares the options.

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

.. _guide-ert-explore:

How sure is each part?
----------------------

The section is only one of those that explain the data. ``explore`` finds many
others, and the parts where they differ are those that the data cannot decide. It
takes about half a minute here. A line with thousands of measurements can take an
hour, so save the figures that you need:

.. code-block:: pycon

   >>> ert = ert.explore(random_state=0)
   >>> print(ert.zone(x=(70, 85), depth=(4, 15)).round(0).to_string())
   low       66.0
   median    78.0
   high      91.0

``zone`` gives the mean resistivity of a target with its :term:`interval <coverage>`:
90 percent of the sections are between ``low`` and ``high``. ``chance`` answers a
question about a limit, such as the resistivity below which you expect a fractured
rock:

.. code-block:: pycon

   >>> chance = ert.chance(below=100)
   >>> section = ert.section_
   >>> zone = section["x"].between(72, 83)
   >>> for low, high in [(4, 10), (18, 26)]:
   ...     part = zone & section["depth"].between(low, high)
   ...     print(f"{low}-{high} m: {chance[part].mean():.0%}")
   4-10 m: 77%
   18-26 m: 16%
   >>> axes = ert.plot(["low", "high"])
   >>> ax = ert.plot_chance(below=100)

.. figure:: /images/user_guide/ert_intervals.png
   :alt: Both ends of the likely resistivities and the chance of less than 100 ohm.m.
   :align: center
   :width: 95%

   The low end, the high end, and the chance that the resistivity is below
   100 ohm.m. The zone is there even at the high end, so it is real. Below 20 m,
   the data no longer decide if it continues.

Look at a structure in both ends. If it is only in one of them, do not drill for it
without other data.

.. warning::

   The sections share one supposition: neighbors are alike. A narrow or sharp
   zone can therefore have a stronger contrast than its interval says. Here the
   true value is 60 ohm.m, below the low end of 66. The interval of one block is
   wider and does hold it.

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
ground surface. :ref:`guide-ert-field` shows what a forgotten hill does, and how to find a
bad electrode.

.. warning::

   The calculation supposes that the ground does not change across the line. A
   zone that the line crosses at a sharp angle looks wider than it is, and an
   object beside the line can appear under it.

Go further
----------

.. toctree::
   :maxdepth: 1

   ert_field_line
   ert_settings

.. code-dropdown:: /../scripts/generate_user_guide_ert.py
   :language: python
   :title: View the script of the figures on this page
