.. _tutorial-pylon-season:

Dry season and doubt
====================

Dry season
----------

The team measured after rain. In the dry season, the ground near the surface loses its water. Suppose that the first layer becomes four times more resistive:

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> from watex.forward import LayeredEarth
   >>> warnings.simplefilter("ignore")
   >>> p1 = wx.VerticalSounding(n_layers=3, array="wenner").fit("P1.bin")
   >>> p2 = wx.VerticalSounding(n_layers=3, array="wenner").fit("P2.bin")
   >>> feet = [(0, 0), (8, 0), (8, 8), (0, 8)]
   >>> plans = {"P1": (p1, 7, feet), "P2": (p2, 5, None)}
   >>> for name, (model, length, places) in plans.items():
   ...     dry = LayeredEarth(model.resistivity_ * [4, 1, 1], model.thickness_)
   ...     now = wx.earth_resistance(model, length, places=places)
   ...     later = wx.earth_resistance(dry, length, places=places)
   ...     print(f"{name}: {now:.1f} ohms now, {later:.1f} ohms in the dry season")
   P1: 6.8 ohms now, 7.0 ohms in the dry season
   P2: 9.1 ohms now, 9.6 ohms in the dry season

Both stay under 10 ohms. A rod that goes deep changes little, because its current leaves in the clay, which stays wet. A rod of 1 m at P2 would go from about 70 to 260 ohms.

Doubt on the layers
-------------------

The curve of P1 fixes the resistivity of the gravel times its thickness. A thin and very resistive gravel gives the same curve as a thick one. For the rod, the thick one is worse. Take the two limits:

.. code-block:: pycon

   >>> product = p1.resistivity_[1] * p1.thickness_[1]
   >>> top, _, clay = p1.resistivity_
   >>> for thick in (2.5, 4.1, 6.5):
   ...     ground = LayeredEarth([top, product / thick, clay], [p1.thickness_[0], thick])
   ...     ohms = [wx.earth_resistance(ground, n, places=feet) for n in (7, 9)]
   ...     print(f"gravel of {thick} m: {ohms[0]:.1f} ohms with 7 m, {ohms[1]:.1f} ohms with 9 m")
   gravel of 2.5 m: 4.6 ohms with 7 m, 3.4 ohms with 9 m
   gravel of 4.1 m: 6.6 ohms with 7 m, 4.2 ohms with 9 m
   gravel of 6.5 m: 23.9 ohms with 7 m, 6.9 ohms with 9 m

If the gravel is thick, rods of 7 m hardly reach the clay. So P1 needs a check on the site: drive the first rod, and note the depth where it goes in easily. This is the top of the clay. Each rod must go at least
2 m below it.

At the end, measure the resistance of the finished earthing with an earth tester. The calculation chooses the rods. It does not replace this test.
