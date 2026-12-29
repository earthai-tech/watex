.. _guide-ert-electrodes-beside:

ERT: Put electrodes beside the line
===================================

In some surveys, not all the electrodes are on the line. For the IP, the current is often put some metres beside it, so that its cable does not disturb the voltage. With the
**equatorial dipole-dipole**, the two dipoles are parallel, for example in a narrow street. :class:`~watex.ERT`, the IP methods and :class:`~watex.TimeLapse` count this distance.

Write the distance
------------------

In a table, give the distance of each electrode from the line (m). An empty one is on the line, and a negative one is on the other side:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> rows = [(a, a + 2 * n, a + 2 * n + 2, 4) for n in range(1, 8) for a in range(0, 46 - 2 * n, 2)]
   >>> plan = wx.ElectricalSurvey(pd.DataFrame(rows, columns=["a", "m", "n", "a_aside"]))
   >>> plan
   ElectricalSurvey(133 measurements, 45 electrodes from 0 to 46 m)
   >>> plan.beside
   True

WATex also reads the files of **Res2dinv** for these arrays: 8 (equatorial dipole-dipole) and 10 (offset pole-dipole, also in the general format).

See why it counts
-----------------

Here the current is 4 m beside the line, over a ground with a zone of 20 ohm.m. The same measurements are inverted again as if A was on the line:

.. code-block:: pycon

   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(200)
   >>> rho[mesh.box(x=(18, 28), depth=(2, 6))] = 20
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, noise=0.01, random_state=0)
   >>> def top(ert):
   ...     table = ert.section_
   ...     part = table["x"].between(4, 14) & (table["depth"] < 1.5)
   ...     return round(table[part]["resistivity"].median(), -1)
   >>> counted = wx.ERT(error="auto").fit(line)
   >>> table = line.to_frame().drop(columns=["a_aside", "resistivity"])
   >>> forgotten = wx.ERT(error="auto").fit(wx.read_ert(table))
   >>> print(f"{top(counted):.0f} ohm.m, and {top(forgotten):.0f} if it is forgotten")
   210 ohm.m, and 30 if it is forgotten

The true ground has 200 ohm.m there.

Know the limits
---------------

- The section is still that of the line: the ground is the same on both sides of it. If it is not, measure several lines and use :class:`~watex.ERT3D`.
- An electrode can be up to 10 times farther across the line than along it. Beyond that, and for two electrodes at the same distance along the line, the measurement is refused.
- pyGIMLi and SimPEG refuse these surveys here. :class:`~watex.ERT3D` takes them, with their true places.
- With a topography, an electrode beside the line has the elevation of the line at its distance. On slopes of 10 to 25 degrees, the largest difference with the
  exact solution was 1 percent.
- It was tested on calculated grounds only. Over two flat layers, the largest difference with the exact solution was 2 percent, and usually less than 1 percent, for electrodes up to 8 times
  the spacing beside the line.
