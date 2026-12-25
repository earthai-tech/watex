.. _example-volume:

Volume of water in a valley
===========================

A valley is filled with sand, and a village wants to know how much water it holds before it plans gardens. One ERT
line crosses the valley. This study goes from the resistivity to a volume, with its uncertainty.

The ground is simulated, so the right answer is known. The floor of the valley is flat, and its sides rise by 12 m. The
elevations of the electrodes go into the survey, so that the slopes do not look like a change of the ground. The sand is
80 m wide and full of water between 4 and 16 m. Its porosity is 25 percent, and the water has 20 ohm.m. Archie's law, :eq:`eq-archie`, gives its resistivity:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> from watex.petrophysics import archie
   >>> x = np.arange(0, 200, 5)
   >>> slope = np.clip(abs(x - 100) - 40, 0, None) / 60
   >>> hills = pd.DataFrame({"x": x, "elevation": 12 * slope**1.5})
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=40)
   >>> plan = plan.with_topography(hills)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(1500)
   >>> rho[mesh.box(x=(60, 140), depth=(0, 4))] = 700
   >>> wet = float(archie(0.25, 20, cementation=1.5))
   >>> rho[mesh.box(x=(60, 140), depth=(4, 16))] = wet
   >>> round(wet)
   160
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)

Extent of the wet sand
----------------------

The limits are sharp, so use the ``"blocky"`` style. The wet sand is where the resistivity is less than 500 ohm.m,
about halfway between the sand and the rock on a logarithmic scale. A well of the valley gives the top of
the water, at 4 m:

.. code-block:: pycon

   >>> ert = wx.ERT(style="blocky").fit(line)
   >>> section = ert.section_
   >>> depths = section["depth"].unique()
   >>> edges = [0.0]
   >>> for middle in depths:
   ...     edges.append(2 * middle - edges[-1])
   >>> height = dict(zip(depths, np.diff(edges)))
   >>> section["area"] = 2.5 * section["depth"].map(height)
   >>> def wet_area(resistivity):
   ...     inside = (resistivity < 500) & (section["depth"] > 4)
   ...     return section["area"][inside]
   >>> print(f"{wet_area(section['resistivity']).sum():.0f} m2, true {80 * 12} m2")
   968 m2, true 960 m2

.. figure:: /images/examples/valley_volume.png
   :alt: The section of the valley with the limit of the wet sand, and the volume of water with its range.
   :align: center
   :width: 100%

   Left: the section, with the simulated sand as a dashed box. Right: the water that can be pumped, from four choices of the limit
   and three values of the drainable part.

Volume
------

The valley is 800 m long. The volume in the pores is the area times the length times the porosity. Turn Archie's law around to get the porosity
of each block:

.. code-block:: pycon

   >>> area = wet_area(section["resistivity"])
   >>> porosity = (20 / section["resistivity"][area.index]) ** (1 / 1.5)
   >>> stored = 800 * float((area * porosity).sum())
   >>> print(f"{stored:,.0f} m3 in the pores, true {800 * 80 * 12 * 0.25:,.0f}")
   173,057 m3 in the pores, true 192,000

.. figure:: /images/examples/valley_porosity.png
   :alt: Porosity of each block of the wet sand, inside the simulated box.
   :align: center
   :width: 100%

   The porosity of each block, with the simulated sand as a dashed box. It is near the true 25
   percent inside, and too low at the borders, where a block mixes the sand and the rock.

A sand keeps a part of its water against its grains. Only the drainable part, or specific yield, flows to a borehole: for a fine to medium sand, often 10 to
25 percent of the volume of the ground. Combine this with the limit that was chosen, 300 to 600 ohm.m:

.. code-block:: pycon

   >>> volumes = []
   >>> for limit in (300, 400, 500, 600):
   ...     inside = (section["resistivity"] < limit) & (section["depth"] > 4)
   ...     for drainable in (0.10, 0.17, 0.25):
   ...         volumes.append(800 * section["area"][inside].sum() * drainable)
   >>> low, middle, high = np.percentile(volumes, [0, 50, 100])
   >>> print(f"from {low:,.0f} to {high:,.0f} m3, middle {middle:,.0f}")
   from 60,067 to 206,443 m3, middle 131,251

Most of the range comes from the drainable part. The limit on the section changes less. A pumping test with an observation
borehole is therefore a better investment than a second section.

Decision
--------

A garden needs about 5 mm of water each day, or 50 m³ for one hectare. With 150 dry days, that is 7,500 m³. Even the low end would
water several hectares for one dry season:

.. code-block:: pycon

   >>> [round(volume / 7500) for volume in (low, middle, high)]
   [8, 18, 28]

.. figure:: /images/examples/valley_gardens.png
   :alt: Gardens for one dry season, 8, 18 or 28 hectares.
   :align: center
   :width: 85%

   The gardens that the water can keep for one dry season, for the lowest, the middle and the highest
   volume.

.. important::

   A reserve is not a yearly income. What can be taken each year is what the rain brings back, and this study does not
   know it. Follow the level of the water in a well for a year before you plan ten hectares.

.. warning::

   One line supposes that the valley is the same over 800 m. Measure two or three lines across it. Clay in the sand lowers the
   resistivity and gives a false water: see :ref:`guide-petrophysics-section`.

.. code-dropdown:: /../scripts/generate_example_volume_of_water.py
   :language: python
   :title: View the script of the figures on this page
