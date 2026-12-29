.. _guide-volume-dates:

3D ERT: Several dates
=====================

It rains on a slope. Where does the water go: straight down, or along a layer to the foot of the slope? :class:`~watex.TimeLapse3D` compares surveys of the same electrodes, and maps what changed.

.. figure:: /images/user_guide/volume_infiltration.png
   :alt: Maps of the change at three depths and four surveys. A square under the rain becomes less resistive, first at the top. Deeper, the change spreads down the slope.
   :align: center
   :width: 100%

   Change of the resistivity under a rain made by hand on 1.5 x 1.5 m. Downslope is to the right. Data of Hübner et al. (2017), CC BY 4.0.

A real rain on a slope
----------------------

Hübner et al. (2017) put 294 electrodes on a slope of 15 degrees with layered soil, and let 670 litres of water rain in 4 h 49 min. A survey was done every 35 minutes. Nine of them are public, in the
`example data of pyGIMLi <https://github.com/gimli-org/example-data>`__, folder ``ert/Huebner2017``:

.. code-block:: python

   files = {f"Survey {n}": f"Huebner2017/{n:03d}.dat" for n in (0, 1, 4, 10, 40)}
   lapse = wx.TimeLapse3D(wx.ERT3D(depth=2)).fit(files)
   lapse.plot(depths=[0.1, 0.4, 0.8])
   lapse.zone(easting=(1.2, 2.6), northing=(0.8, 2), depth=(0, 0.2))

.. list-table:: Change since the first survey, in percent
   :header-rows: 1

   * - Depth
     - Under the rain, survey 4
     - Under the rain, survey 40
     - 1 m downslope, survey 4
     - 1 m downslope, survey 40
   * - 0 to 0.2 m
     - −49
     - −47
     - −4
     - −6
   * - 0.2 to 0.5 m
     - −46
     - −32
     - −9
     - −17
   * - 0.5 to 0.8 m
     - −33
     - −20
     - −11
     - −19
   * - 0.8 to 1.1 m
     - −18
     - −11
     - −7
     - −12
   * - 1.1 to 1.4 m
     - −10
     - −6
     - −5
     - −7

Under the rain, the deeper soil dries again, while 1 m downslope the change still grows, mostly under 0.2 m. So a part of the water follows the layers. The authors, with their own inversion and sensors in the soil, found this too: most of the change stays above
1.1 m, where a coarser layer holds the water back, and it spreads down the slope between 0.5 and 1.1 m. They give changes of up to about −50 %. Two metres downslope, WATex finds 2 % or less from survey 4 on.

One difference: WATex still shows a change of 10 % below 1.1 m under the rain, where the authors see none. The smoothing carries it down.

Use it on your site
-------------------

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_site_survey(rows=5, columns=8, spacing=1)
   >>> salt = wx.KnownVolume(30, easting=(2, 5), depth=(0.5, 2))
   >>> before, after = wx.Ground3D(100), wx.Ground3D(100, zones=[salt])
   >>> sites = {
   ...     "Monday": before.simulate(plan, noise=0.005, random_state=0),
   ...     "Friday": after.simulate(plan, noise=0.005, random_state=1),
   ... }
   >>> lapse = wx.TimeLapse3D().fit(sites)
   >>> zone = lapse.zone(easting=(2, 5), depth=(0.5, 2))
   >>> bool(zone.loc["Friday", "change"] < -20)
   True

- ``lapse.add("Sunday", survey)`` adds a date, without calculating the others again.
- ``lapse.plot(kind="clear")`` hides what the errors alone can give.
- ``lapse.quality_`` says how much the data changed, and how well this change is explained.
- ``temperatures=`` takes away the effect of the season: see :ref:`guide-monitoring-landfill`.
- With ``TimeLapse3D(wx.IP3D())``, the change of the polarization is found too.
- One file of RES3DINV with several dates is read by itself: ``lapse.fit("dates.dat")``.

What it does not do
-------------------

- The change is smoothed, so a sharp wet front becomes gradual, and its largest value is too small.
- When the data changed little, as at survey 1, small spots near the electrodes are errors. Look at ``kind="clear"``.
- The first date is the reference. If it is noisy, all the changes are.
- The public files have numbers and no hour. We take them as the numbers of the surveys.

.. paper:: Hübner et al. (2017)
   :doi: 10.5194/hess-21-5181-2017

   Hübner, R., Günther, T., Heller, K., Noell, U., and Kleber, A. (2017). Impacts of a capillary barrier on infiltration and subsurface stormflow in layered slope deposits monitored with 3-D ERT and hydrometric
   measurements. *Hydrology and Earth System Sciences*, **21**, 5181–5199.

.. code-dropdown:: /../scripts/check_real_sites.py
   :language: python
   :title: View the script of this page
