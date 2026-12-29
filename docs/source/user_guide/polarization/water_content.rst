.. _guide-water-content:

Water content of a waste
========================

How much water does a landfill hold? The answer decides how much leachate can come out, and how well the waste decays. A borehole says it at one place.
:class:`~watex.WaterContent` turns the resistivity of a whole section into a water content, and gives a **range**, because the law of a waste is never well known.

.. figure:: /images/user_guide/water_content_range.png
   :alt: Resistivity of a waste, then the low end, the median and the high end of its water content.
   :align: center
   :width: 85%

   A simulated waste. Its base is wet, and so is one place above it. From top to bottom: the resistivity, then the low end, the median and the high end of the water content.

Law of a waste
--------------

Archie's law, :eq:`eq-archie`, with the volumetric water content :math:`\theta` in place of the porosity and the saturation:

.. math::
   :label: eq-water-content

   \rho = a \, \rho_w(T) \, \theta^{-m}, \qquad \rho_w(T) = \frac{\rho_{25}}{1 + 0.02 \, (T - 25)}

:math:`\rho_{25}` is the resistivity of the leachate at 25 °C, and :math:`T` the temperature of the ground. Dumont et al. (2016) measured :math:`a = 1.53` and :math:`m = 2.10` on the waste of one landfill
in Belgium, and a conductivity that grows by 2.1 percent for each degree. Your waste is another one. So WATex does not take one law. It draws many of them, each with one section that explains the
measurements, and gives the values that hold 90 percent of the answers. Wang and Heimovaara (2025) also use many laws and many grounds, with a neural network, and without a section.

.. paper:: Dumont et al. (2016)
   :doi: 10.1016/j.wasman.2016.02.013

   Dumont, G., Pilawski, T., Dzaomuho-Lenieregue, P., Hiligsmann, S., Delvigne, F., Thonart, P., Robert, T., Nguyen, F., Hermans, T. (2016). Gravimetric water distribution assessment
   from geoelectrical methods (ERT and EMI) in municipal solid waste landfill. *Waste Management*, **55**, 129-140.

.. paper:: Wang and Heimovaara (2025)
   :doi: 10.1029/2025GL117384

   Wang, L., Heimovaara, T. J. (2025). Quantifying water content of a landfill with ERT data by Bayesian evidential learning. *Geophysical Research Letters*, **52** (20), e2025GL117384.

What you need
-------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Value
     - Where it comes from
   * - ``water_resistivity``
     - The conductivity of the leachate, from a pipe or a pond. It must be the one of your site. 20 000 µS/cm at 25 °C is 10 000 / 20 000 = 0.5 ohm.m. Give the lowest and the highest one
   * - ``temperature``
     - The temperature of the ground. A waste that decays can have 40 to 60 °C. Give a number, a range such as ``(20, 45)``, or a table with ``depth`` and ``temperature``
   * - ``chargeability``
     - Measure the :ref:`IP <guide-ip>` with the resistivity. In a real waste it changes the answer a lot: see :ref:`guide-water-content-grains`
   * - ``samples``
     - Optional, and the best help: water contents from one borehole or more

Find the water
--------------

The dry waste of this example holds 22 percent of water, the wet base 48 percent, and the wet place at 50 to 80 m 40 percent. The leachate has 0.5 ohm.m, and the ground is warmer with the depth:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=36, spacing=5)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> content = mesh.fill(0.22)
   >>> content[mesh.box(depth=(12, 100))] = 0.48
   >>> content[mesh.box(x=(50, 80), depth=(4, 9))] = 0.40
   >>> heat = pd.DataFrame({"depth": [0, 5, 20], "temperature": [15, 30, 45]})
   >>> middle = (mesh.depth[1:] + mesh.depth[:-1]) / 2
   >>> degrees = np.interp(middle, heat["depth"], heat["temperature"])
   >>> warm = np.repeat(1 + 0.02 * (degrees - 25), len(mesh.x) - 1)
   >>> ground = wx.Ground2D(mesh, 1.5 * 0.5 / warm * content**-2.1)
   >>> ert = wx.ERT().fit(ground.simulate(plan, random_state=0))
   >>> ert = ert.explore(40, random_state=0)
   >>> water = wx.WaterContent((0.4, 0.7), temperature=heat, random_state=0).fit(ert)
   >>> water.zone(x=(30, 140), depth=(0, 10)).round(2)
              low  median    high
   mean      0.17    0.24    0.32
   height    1.90    2.65    3.48
   volume  208.84  291.14  383.19

``zone`` gives three numbers: the mean water content, the same water as a layer of so many meters, and its volume for each meter across the line (m3). Without limits, it is for the whole section.

Use ``explore`` first, as here. Without it, the range holds the error of the law, and not that of the section, and WATex says so.

.. important::

   All the blocks share the same law. If it is wrong, all of them are wrong on the same side. So the mean of a large zone is not better known than one block, and you must not add the ends of the blocks. ``zone`` does it right.

.. _guide-water-content-samples:

Samples from boreholes
----------------------

A few samples say which laws are possible on your site. Give a fraction of the **volume**. If the laboratory gives the water for each kilogram of dry waste, multiply it by the dry density (t/m3):

.. code-block:: pycon

   >>> samples = pd.DataFrame(
   ...     {
   ...         "site": ["B1"] * 5 + ["B2"] * 5,
   ...         "x": [40] * 5 + [65] * 5,
   ...         "depth": [2, 6, 10, 14, 17] * 2,
   ...         "water_content": [
   ...             0.20, 0.25, 0.23, 0.46, 0.50, 0.24, 0.37, 0.27, 0.44, 0.49,
   ...         ],
   ...     }
   ... )
   >>> drilled = wx.WaterContent((0.4, 0.7), temperature=heat, random_state=0)
   >>> drilled = drilled.fit(ert, samples=samples)
   >>> drilled.zone(x=(30, 140), depth=(0, 10)).round(2)
              low  median    high
   mean      0.23    0.26    0.30
   height    2.48    2.88    3.31
   volume  273.25  317.07  364.21

.. figure:: /images/user_guide/water_content_samples.png
   :alt: The low and the high end with two boreholes, whose samples have the colors of the section.
   :align: center
   :width: 85%

   The two ends are now closer. The circles are the samples, with the same colors.

``check_samples`` hides each borehole, and predicts it from the others:

.. code-block:: pycon

   >>> drilled.check_samples()[["samples", "measured", "found", "error"]].round(2)
         samples  measured  found  error
   site
   B1          5      0.33   0.30   0.06
   B2          5      0.36   0.36   0.06

``law_`` has the values of the law that agree with the samples. The three of them can replace each other, so do not read them as a measurement of the leachate.

.. _guide-water-content-grains:

When the waste itself conducts
------------------------------

Archie's law says that the water carries all the current. In an old waste, a part of it goes along the surface of the grains, as in clay. Without a correction, this part looks like water.

The same surface makes the ground polarized. So when the section has a chargeability, WATex uses it to take this part away:

.. math::
   :label: eq-surface-current

   \frac{1}{\rho} = \frac{\theta^{m}}{a \, \rho_w(T)} + \frac{m_n}{R}, \qquad m_n = \frac{m_a}{1000 \, \rho}

:math:`m_n` is the :term:`normalized chargeability`, with :math:`m_a` in mV/V. Richard et al. (2026) give :math:`R = 0.10 \pm 0.02` for soils and sediments. An instrument sees only one part of the polarization, and a waste is not a
soil, so WATex tries all the values from 0.05 to 0.2 (``polarization_ratio``).

Give a fitted :class:`~watex.IP` in place of the ERT. Nothing else changes:

.. code-block:: pycon

   >>> part = mesh.fill(50.0)
   >>> with_grains = wx.Ground2D(
   ...     mesh, ground.resistivity * 0.5, chargeability=part
   ... )
   >>> ip = wx.IP().fit(with_grains.simulate(plan, random_state=0))
   >>> for ratio in (None, 0.1):
   ...     water = wx.WaterContent(
   ...         0.5,
   ...         temperature=heat,
   ...         factor=1.5,
   ...         exponent=2.1,
   ...         polarization_ratio=ratio,
   ...     ).fit(ip)
   ...     mean = water.zone(x=(30, 140), depth=(0, 10)).loc["mean"]
   ...     print(ratio, mean["median"].round(2))
   None 0.34
   0.1 0.24

Here the grains carry half of the current. The first line takes it for water, and the second one finds the content of the example again.

.. paper:: Richard et al. (2026)
   :doi: 10.1093/gji/ggag067

   Richard, J., Ghorbani, A., Revil, A., Pauw, P. S., Nijsten, G.-J., Delsman, J. R., Harting, R., Gunnink, J. L., Monney, J., Vaudelet, P. (2026). Induced polarization of soils and unconsolidated sediments.
   *Geophysical Journal International*, **245** (1), ggag067.

Is the range right?
-------------------

We tested 24 simulated landfills. Each one had its own law and its own leachate, inside of the ranges that were given, and a water content that changed from place to place:

.. list-table::
   :header-rows: 1
   :widths: 30 24 22 24

   * - Given
     - Mean of the waste inside of the range
     - Error of the mean
     - Width of the range
   * - Leachate within a factor of 2, no sample
     - 22 of 24
     - 4.2 % of the volume
     - 18 %
   * - The same, with two boreholes
     - 24 of 24
     - 1.5 %
     - 8 %

Two boreholes make the error three times smaller. The samples of one borehole are alike, so three of them count as one: without this rule, which was chosen on 24 other landfills, the range was too narrow. For one block, the range held the
truth in 92 percent of the cases without samples, and in 88 percent with them. The temperature changed the mean less than the law did: with 25 °C everywhere, the error was the same.

These landfills follow Archie's law, without a current along the grains. A real waste is harder.

.. _guide-water-content-real:

On a real landfill
------------------

The Heferlbach landfill, in Lower Austria, has three open lines with resistivity and polarization, and seven pits that reached the bottom of the waste, at 2.7 to 4.3 m. Steiner et al. (2022) calculated its water content
from the seismic velocity and the resistivity together. We compared the waste around each pit with their result, with their water of 5 ohm.m and no sample. One pit is near two lines, so there are 8 places:

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - WATex used
     - Published value inside of the range
     - Usual error
     - Mean water content
   * - Resistivity only
     - 0 of 8
     - 45 % of the volume
     - 24 to 69 %
   * - Resistivity and chargeability
     - 7 of 8
     - 17 %
     - 19 to 47 %

The published values go from 9 to 23 percent. So:

- **Without the chargeability, the answer was wrong everywhere.** This waste has 40 to 90 mV/V, and it conducts by itself.
- With it, the median is still too high at the 8 places, and the range is wide: from 7 to 59 percent in one of them. It says that the water is not well known, which is true. Take samples.

The published values are a calculation too, with the same electrical data. The authors compared it with samples, and found a usual error of 17 percent of the value. The samples themselves are not in the open data, so we could not use them.
This is one landfill only.

.. paper:: Steiner et al. (2022)
   :doi: 10.1016/j.wasman.2022.05.020

   Steiner, M., Katona, T., Fellner, J., Flores Orozco, A. (2022). Quantitative water content estimation in landfills through joint inversion of seismic refraction and electrical resistivity data considering surface conduction.
   *Waste Management*, **149**, 21-32. Data: `Zenodo 5788393 <https://doi.org/10.5281/zenodo.5788393>`__, CC BY 4.0.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Option
     - Default
     - When to change it
   * - ``factor``, ``exponent``
     - (1, 2.2), (1.8, 2.4)
     - You measured the law of your waste, for example with :class:`~watex.petrophysics.ArchieModel`. The usual ranges are ours, around the values of Dumont et al. (2016)
   * - ``polarization_ratio``
     - (0.05, 0.2)
     - Your laboratory measured it. ``None`` leaves the chargeability out
   * - ``largest``
     - 0.7
     - You know the porosity of the waste. No water content passes it
   * - ``sample_error``
     - 0.05
     - A sample is much smaller than a block. Give more for a very mixed waste
   * - ``n_draws``
     - 500
     - More for steadier ends

Limits
------

- **Clay, metal and ash conduct too.** Without a chargeability, they look like water. With one, metal is still a problem, because it is polarized for another reason.
- The leachate often changes with the depth. Rain makes it fresher near the surface, and the water content there is then too low. Give a wide range, or treat the two parts apart.
- A section is smooth. A thin wet layer looks thicker and drier than it is.
- A plastic liner stops the current. What is below it can not be seen.

Complete script for your data
-----------------------------

``python study_water_content.py line.dat --water-resistivity 0.4,0.7 --temperature 15,45 --samples samples.csv``. Without a file, it uses a simulated waste. In a terminal, use :ref:`watex water-content <cli-water-content>`.

.. code-dropdown:: /../scripts/study_water_content.py
   :language: python
   :title: View the script: study_water_content.py

.. code-dropdown:: /../scripts/check_water_content.py
   :language: python
   :title: View the script of the test

.. code-dropdown:: /../scripts/check_real_landfill.py
   :language: python
   :title: View the script of the test on a real landfill

.. code-dropdown:: /../scripts/generate_user_guide_water_content.py
   :language: python
   :title: View the script of the figures on this page
