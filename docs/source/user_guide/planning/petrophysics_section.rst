.. _guide-petrophysics-section:

Rock physics: Porosity from a section
=====================================

The laws of :ref:`guide-petrophysics` were fitted on samples. This page applies them to an ERT
section, and shows the two mistakes that change the answer most: to forget the clay, and to guess the
water. All the data are
simulated, so the right answer is known.

Section with a known answer
---------------------------

The rock has a porosity of 8 percent. A weathered zone between 60 and 100 m has 25 percent. The water has
40 ohm.m, and the grains add a :term:`surface conductivity` of 0.002 S/m
(:eq:`eq-surface-conductivity`), as a little clay does:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> from watex.petrophysics import ArchieModel, SurfaceConductivityModel
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> porosity = mesh.fill(0.08)
   >>> porosity[mesh.box(x=(60, 100), depth=(4, 18))] = 0.25
   >>> rho = 1 / (porosity**1.9 / 40 + 0.002)
   >>> ground = wx.Ground2D(mesh, rho)
   >>> ert = wx.ERT().fit(ground.simulate(plan, random_state=0))

Two measurements in the laboratory give the laws. Six samples, cleaned of their clay, give the exponent, and one
sample with four waters gives the current of the grains:

.. code-block:: pycon

   >>> samples = [0.08, 0.12, 0.16, 0.20, 0.25, 0.30]
   >>> resistivity = [2446, 1100, 640, 384, 299, 206]
   >>> law = ArchieModel().fit(samples, resistivity, 20)
   >>> water = np.array([0.5, 2, 10, 50])
   >>> rock = 1 / (0.2**1.9 / water + 0.002)
   >>> grains = SurfaceConductivityModel().fit(rock, water)
   >>> round(law.cementation_, 2), round(grains.surface_conductivity_, 4)
   (1.9, 0.002)

Correction of the surface conductivity
--------------------------------------

Archie's law wants the resistivity that the rock would have without clay. Conductivities add, so take away
the one of the grains first:

.. code-block:: pycon

   >>> table = ert.section_
   >>> measured = table["resistivity"]
   >>> pores = 1 / measured - grains.surface_conductivity_
   >>> table["clean"] = 1 / pores.where(pores > 0)
   >>> places = {"zone": ((65, 95), (6, 15)), "rock": ((15, 50), (6, 12))}
   >>> for name, (x, depth) in places.items():
   ...     part = table["x"].between(*x) & table["depth"].between(*depth)
   ...     rho = table[part][["resistivity", "clean"]].median()
   ...     raw, clean = law.porosity(rho, water_resistivity=40)
   ...     print(f"{name}: {raw:.2f} without the correction, {clean:.2f} with it")
   zone: 0.36 without the correction, 0.24 with it
   rock: 0.28 without the correction, 0.08 with it

Without the correction, the rock seems to have 28 percent of porosity instead of 8, and the zone 36
instead of 25. The section looks full of water. With it, both are right within 2 percent of
porosity.

.. figure:: /images/user_guide/petrophysics_section.png
   :alt: Three porosity sections: the truth, without and with the correction for clay.
   :align: center
   :width: 95%

   The true porosity, the one of Archie's law alone, and the one after the correction.

The correction has a limit. In the rock, the pores carry only a tenth of the current, so it takes the
difference of two numbers that are nearly equal, and a small error of the section becomes a large one.
The median of a zone is safer than one block. A block that conducts less than the grains alone would has
no answer, and stays empty.

Effect of the water resistivity
-------------------------------

The resistivity of the water comes next. Measure it in a well of the area, with a conductivity
meter: 250 µS/cm is 40 ohm.m. See what an error of 25 percent does to the zone:

.. code-block:: pycon

   >>> part = table["x"].between(65, 95) & table["depth"].between(6, 15)
   >>> clean = table[part]["clean"].median()
   >>> for water in (30, 40, 50):
   ...     print(water, "ohm.m:", round(float(law.porosity(clean, water)), 2))
   30 ohm.m: 0.2
   40 ohm.m: 0.24
   50 ohm.m: 0.27

The answer moves by 3 to 4 percent of porosity on each side. Write the range and not one number: here, 20 to
27 percent.

.. important::

   A porosity is not a flow. Clay is very porous and gives no water. Use it with the
   :ref:`chargeability <guide-ip-clay>` to find the clay, and with a
   :ref:`pumping test <guide-pumping>` to know what a borehole can give.

.. code-dropdown:: /../scripts/generate_user_guide_petrophysics_section.py
   :language: python
   :title: View the script of the figure on this page
