.. _tutorial-bagoue-soundings:

Soundings and layers
====================

The profiles say where. The soundings say how deep. The team made four of them on the western lines, with AB/2 from 1 to
100 m. This page draws the curves, checks them against the profiles, finds the layers, and compares them with the
models that were made at the time with IPI2Win. The method is explained in :ref:`the chapter on soundings <guide-sounding>`.

Curves
------

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> table = pd.read_csv("gbalo_soundings.csv")
   >>> table.iloc[[0, 1, 14, 16, 25, 27, 31]]
       AB/2  MN/2   SE1  SE2   SE3  SE4
   0      1   0.4   943  294  1125  457
   1      2   0.4  1179  502  1345  582
   14    20   1.0   159   45   321  122
   16    20   5.0   168   97   206   72
   25    60   5.0   100   62    67   72
   27    60  10.0    80   70    88   85
   31   100  10.0   142   95   156  110

.. figure:: /images/tutorials/bagoue/soundings.png
   :alt: The four sounding curves with their models.
   :align: center
   :width: 100%

   The four soundings (points) and their models of four layers (blue lines). The orange steps are the layers, and the gray area is the ohmic area. Where the same AB/2
   was measured twice, WATex joins the two values in one point.

All four curves have the same form. They start with a dry and resistive ground, go down to a minimum near AB/2 = 35 to 55 m, then
rise slowly. The low part is the weathered zone, and the rise is the rock under it.

Precision of the measurements
-----------------------------

Some AB/2 were measured twice, with two distances MN. The two values should be equal:

.. code-block:: pycon

   >>> twice = table[table["AB/2"].isin([20, 24, 55, 60])]
   >>> low = twice.groupby("AB/2")[["SE1", "SE2", "SE3", "SE4"]].min()
   >>> high = twice.groupby("AB/2")[["SE1", "SE2", "SE3", "SE4"]].max()
   >>> (high / low).round(2)
          SE1   SE2   SE3   SE4
   AB/2
   20    1.06  2.16  1.56  1.69
   24    1.03  2.03  1.22  1.23
   55    1.32  1.22  1.46  1.26
   60    1.25  1.13  1.31  1.18

The differences go from 3 percent to a factor of about 2. The two series of SE2 do not meet at 20 and 24 m, and WATex shifts
them to join the curve. The real error of these soundings is therefore about 10 percent, and not the 5 percent
that WATex expects by default. Say it with ``error=0.1``, so that the intervals are honest.

A check of the profiles
-----------------------

At AB/2 = 100 m with MN/2 = 10 m, a sounding is the same measurement as the profile at its station. Compare them:

.. code-block:: pycon

   >>> profile = {"SE1": 50, "SE2": 135, "SE3": 140, "SE4": 95}
   >>> last = table.iloc[-1]
   >>> pd.DataFrame({"profile": profile, "sounding": last[list(profile)].astype(int)})
        profile  sounding
   SE1       50       142
   SE2      135        95
   SE3      140       156
   SE4       95       110

SE2, SE3 and SE4 agree within 45 percent. SE1 does not: 142 ohm.m, almost three times the 50 ohm.m of line 11. The two lines that cross there
gave 132 and 137. **The lowest value of the site was a bad measurement**, and the sounding placed on it is not in a special
zone.

Number of layers
----------------

A model with more layers always fits better. Keep the smallest number after which the misfit no longer falls much:

.. code-block:: pycon

   >>> names = ["SE1", "SE2", "SE3", "SE4"]
   >>> misfit = pd.DataFrame(
   ...     {
   ...         n: [
   ...             wx.VerticalSounding(n_layers=n, error=0.1)
   ...             .fit("gbalo_soundings.csv", sounding=name)
   ...             .misfit_
   ...             for name in names
   ...         ]
   ...         for n in (3, 4, 5)
   ...     },
   ...     index=names,
   ... )
   >>> misfit.round(1)
           3     4     5
   SE1  13.9  11.1   9.8
   SE2  11.8   5.3   5.2
   SE3  10.9   8.7   8.6
   SE4  14.3  11.8  10.6

With four layers, the misfits are close to the 10 percent of the measurements. The fifth layer gains almost nothing. We keep four.

Layers
------

.. code-block:: pycon

   >>> models = {
   ...     name: wx.VerticalSounding(n_layers=4, error=0.1).fit(
   ...         "gbalo_soundings.csv", sounding=name
   ...     )
   ...     for name in names
   ... }
   >>> depths = pd.DataFrame({name: m.depth_ for name, m in models.items()}).T
   >>> depths.columns = ["bottom 1", "bottom 2", "bottom 3"]
   >>> depths.round(0).astype(int)
        bottom 1  bottom 2  bottom 3
   SE1         3         9        19
   SE2         0         3        37
   SE3         4        14        36
   SE4         2        10        20
   >>> values = pd.DataFrame({name: m.resistivity_ for name, m in models.items()}).T
   >>> values.columns = ["layer 1", "layer 2", "layer 3", "layer 4"]
   >>> values.map(lambda ohm_m: float(f"{ohm_m:.2g}")).astype(int)
        layer 1  layer 2  layer 3  layer 4
   SE1     1200      400       18     2200
   SE2      190     1300       26      340
   SE3     1000      300       33     1400
   SE4      400      180       19      320

The resistivities have two digits here. More digits would mean nothing with errors of 10 percent.

.. figure:: /images/tutorials/bagoue/layers.png
   :alt: Four columns of layers with their resistivities and depths.
   :align: center
   :width: 90%

   The layers under the four soundings, with their resistivities. The bar at the right of each column is the 95 percent interval of
   the bottom of layer 3, computed from its thickness. Where it leaves the figure, the depth is not known.

Read a column from the top:

1. a dry and hard surface, a few metres thick;
2. a drier part of the weathered zone. At SE2 it is very thin;
3. a conductive layer, below 35 ohm.m: clay and weathered rock with water;
4. rock. Its resistivity is badly known, because AB/2 = 100 m sees only its top.

The important difference is the third layer. It is 34 m thick at SE2 and 22 m at SE3, but about 10 m at SE1 and SE4.

What the data do not say
------------------------

Look at the intervals before you use a depth:

.. code-block:: pycon

   >>> models["SE2"].layers_[["thickness", "thickness_low", "thickness_high"]].round(0)
          thickness  thickness_low  thickness_high
   layer
   1            0.0            0.0             8.0
   2            3.0            1.0             6.0
   3           34.0           19.0            62.0
   4            NaN            NaN             NaN
   >>> models["SE1"].layers_[["thickness", "thickness_low", "thickness_high"]].round(0)
          thickness  thickness_low  thickness_high
   layer
   1            3.0            2.0             5.0
   2            6.0            4.0             8.0
   3           10.0            0.0           241.0
   4            NaN            NaN             NaN

At SE2, the thickness of layer 3 is between 19 and 62 m. At SE1, it is not known at all: a thin and very conductive layer gives the same curve
as a thick and less conductive one. This is the :term:`equivalence` of soundings, and WATex writes it in its log:

.. code-block:: pycon

   >>> print(models["SE1"].fit_log_[-1])
   The thickness of layer 3 is uncertain by more than a factor 2. The data only fix thickness / resistivity = 0.581 S.

So a sentence such as "the rock is at 19 m" is false at SE1, while "the conductive zone goes down to about 37 m" is reasonable at SE2.

Comparison with IPI2Win
-----------------------

The archive holds the models that were made at the time with IPI2Win. Their files do not say clearly which sounding each model belongs to, so we compute the curve
of three of them and compare it with the data:

.. code-block:: pycon

   >>> import numpy as np
   >>> from watex.forward import LayeredEarth
   >>> old = {
   ...     "SE1": ([732, 3573, 411, 16.8, 8056], [0.641, 0.676, 7.32, 11.3]),
   ...     "SE2": ([133, 2852, 37, 4241], [0.383, 0.785, 37.5]),
   ...     "SE4": ([247, 1636, 63.9, 496, 7.75, 15335], [0.333, 0.596, 0.961, 3.23, 6.65]),
   ... }
   >>> for name, (rho, thickness) in old.items():
   ...     curve = LayeredEarth(rho, thickness).response(table["AB/2"])
   ...     error = np.sqrt(np.mean(np.log(table[name] / curve) ** 2))
   ...     print(name, f"{100 * error:.0f} %", f"{sum(thickness):.0f} m")
   SE1 11 % 20 m
   SE2 17 % 39 m
   SE4 15 % 12 m

The last number is the depth of the rock in the old model. WATex finds 19, 37 and 20 m. For SE1 and SE2, the two programs agree within 2 m. For SE4, they give 12 and
20 m, and both fit the data to about 15 percent or better: this is the equivalence again. The old models have five or six layers, some thinner than one metre. The data
cannot confirm such details.

Ohmic area
----------

The ohmic area of the paper measures how long the curve stays under the line of a perfect rock, from AB/2 = 45 m. A large area is a sign of fractures below
the weathered zone:

.. code-block:: pycon

   >>> {name: round(m.ohmic_area_, -1) for name, m in models.items()}
   {'SE1': 470.0, 'SE2': 300.0, 'SE3': 3450.0, 'SE4': 620.0}

SE3 has by far the largest area: its curve keeps falling until 55 m and stays low. Keep this number in mind, but do not decide with it alone. It depends on the level of the
curve and on a few measurements at the end.

.. list-table:: What the soundings say
   :header-rows: 1
   :widths: 12 30 28 30

   * - Point
     - For it
     - Against it
     - Conclusion
   * - SE1
     - Lowest value of the profiles
     - That value is wrong, thin conductive layer
     - Leave it
   * - SE2
     - Thickest conductive layer, best known depth
     - Curve jumps where MN changes
     - Good
   * - SE3
     - Largest ohmic area, thick layer
     - 10 m beside the low of the profile
     - Good, move it by 10 m
   * - SE4
     - Clear low of 95 ohm.m
     - Thin conductive layer
     - Reserve

Next: :ref:`what the known boreholes of the region say <tutorial-bagoue-boreholes>`.
