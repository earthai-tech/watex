.. _example-rock-depth:

Depth of the rock and metres to drill
=====================================

The price of a borehole is mostly a price for each metre. Four soundings
were measured at Boundiali, in the north of Ivory Coast. Before the contract is signed,
the question is the depth of the hard rock: the drill has to pass the weathered ground and enter the rock below, where the
fractures carry the water.

Read the four soundings, and keep the depth of the last contact with its interval:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> from watex.io import read_soundings
   >>> table = wx.datasets.load_boundiali(sounding=None)
   >>> models = {
   ...     name: wx.VerticalSounding(n_layers=3).fit(sounding)
   ...     for name, sounding in read_soundings(table).items()
   ... }
   >>> rows = {}
   >>> for name, ves in models.items():
   ...     soil, weathered = ves.layers_.iloc[0], ves.layers_.iloc[1]
   ...     rows[name] = {
   ...         "rock": ves.depth_[-1],
   ...         "low": soil["thickness_low"] + weathered["thickness_low"],
   ...         "high": soil["thickness_high"] + weathered["thickness_high"],
   ...         "misfit": ves.misfit_,
   ...     }
   >>> rock = pd.DataFrame(rows).T
   >>> rock.round(1)
        rock   low  high  misfit
   SE1  46.5  38.2  56.7     2.9
   SE2  37.0  31.9  42.9     4.4
   SE3  42.2  35.4  50.3     2.1
   SE4  30.1  25.4  35.6     2.3

All the models fit within 5 percent, so three layers are enough. The interval adds the
extremes of the two layers above the rock. It is a careful one, because the two are
rarely wrong in the same direction.

.. figure:: /images/examples/boundiali_rock_depth.png
   :alt: Four columns of layers, with an error bar at the top of the rock.
   :align: center
   :width: 100%

   Left: the four curves and their models. Right: the layers under each sounding. The
   bar is the 95 percent interval of the depth of the rock.

.. figure:: /images/examples/boundiali_models.png
   :alt: Resistivity with depth under the four soundings, with the interval of each layer.
   :align: center
   :width: 100%

   The three layers of each sounding. The blue band is the 95 percent interval of the resistivity:
   narrow in the two upper layers, and very wide in the rock.

SE4 has the rock closest to the surface, at 30 m, and SE1 the deepest, at 46 m. The
fractures are below the contact. With 30 m in the rock, a usual choice that you
should adapt to your region, the metres to pay are:

.. code-block:: pycon

   >>> budget = (rock[["rock", "high"]] + 30).round(0)
   >>> budget.columns = ["expected", "careful"]
   >>> budget
        expected  careful
   SE1      76.0     87.0
   SE2      67.0     73.0
   SE3      72.0     80.0
   SE4      60.0     66.0

.. figure:: /images/examples/boundiali_budget.png
   :alt: Metres to drill for each sounding, in three parts.
   :align: center
   :width: 85%

   The metres to pay: down to the rock, 30 m in the rock, and the margin for a rock deeper than
   expected.

Write the second column in the contract. The first one is the most probable, and a
borehole that stops in the weathered ground because the budget is finished is the most
expensive of all.

.. note::

   The resistivity of the rock itself is badly known, because the current hardly reaches
   it. This does not change the depth of the contact much, and the intervals take it
   into account.

:ref:`guide-sounding` explains the intervals and the number of layers.

.. code-dropdown:: /../scripts/generate_example_depth_of_the_rock.py
   :language: python
   :title: View the script of the figures on this page
