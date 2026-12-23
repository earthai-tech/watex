.. _tutorial-pylon-rods:

Length of the rods
==================

:func:`~watex.earth_resistance` computes the current around the rod through all the layers.

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> p1 = wx.VerticalSounding(n_layers=3, array="wenner").fit("P1.bin")
   >>> p2 = wx.VerticalSounding(n_layers=3, array="wenner").fit("P2.bin")
   >>> print("length    P1    P2")
   length    P1    P2
   >>> for length in (2, 3, 5, 6, 8, 12, 15):
   ...     ohms = [wx.earth_resistance(p, length) for p in (p1, p2)]
   ...     print(f"{length:4} m {ohms[0]:6.1f} {ohms[1]:5.1f}")
      2 m  233.9  22.6
      3 m  195.6  14.2
      5 m  141.3   9.1
      6 m   37.9   8.0
      8 m   17.4   7.6
     12 m    8.9   7.5
     15 m    6.6   7.4

.. figure:: /images/tutorials/pylon/rods.png
   :alt: Resistance against length. P1 falls when the rod reaches the clay, and P2 stays flat below 6 m.
   :align: center
   :width: 85%

   At P1 the curve falls when the rod leaves the gravel. At P2 it stays flat after the rock.

At P2, one rod of 5 m is under the limit, and 15 m would be a waste. At P1, one rod needs 12 m.

Several rods
------------

It is hard to drive 12 m through gravel. Four rods, one at each foot of the pylon, share the current. Give their places in metres:

.. code-block:: pycon

   >>> feet = [(0, 0), (8, 0), (8, 8), (0, 8)]
   >>> for length in (3, 6, 7, 8):
   ...     ohms = wx.earth_resistance(p1, length, places=feet)
   ...     print(f"four rods of {length} m: {ohms:.1f} ohms")
   four rods of 3 m: 52.2 ohms
   four rods of 6 m: 10.6 ohms
   four rods of 7 m: 6.8 ohms
   four rods of 8 m: 5.2 ohms

Four rods of 3 m stay in the gravel and do not help. Four rods of 7 m reach the clay, and give less than 10 ohms.

Four rods are not four times better than one, because each rod sits in the current of the others:

.. code-block:: pycon

   >>> one = wx.earth_resistance(p1, 7)
   >>> four = wx.earth_resistance(p1, 7, places=feet)
   >>> round(one / four, 1)
   3.5

.. admonition:: What the function does not count

   The rods are vertical and touch the ground well, and the current is steady. The concrete feet, the buried cables and the shock of lightning are not in the calculation. The voltage that a person can touch near the pylon is another
   study, for the electrical engineer.
