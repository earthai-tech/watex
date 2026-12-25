.. _guide-ert-lines:

ERT: Several lines on one page
==============================

When a site has several lines, the question is often whether a zone goes on from one line to the next. Separate figures can
mislead you: each one has its own colors, so the same red can be 500 ohm.m on one line and 2,000 on another.
:func:`~watex.plot_lines` draws all the sections with the same colors and the same distances.

.. figure:: /images/user_guide/ert_lines.png
   :alt: Six sections with hills, in three rows of two, with one scale of colors at the bottom.
   :align: center
   :width: 100%

   Six simulated lines, 100 m apart. The clay in blue moves by 10 m from each line to the next.

Draw the lines
--------------

Fit each line, then give them with their names, in the order of the page:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("wenner", n_electrodes=20, separations=range(1, 6))
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> lines = {}
   >>> for name, left in {"L0": 20, "L100": 35, "L200": 50}.items():
   ...     rho = mesh.fill(600)
   ...     rho[mesh.box(x=(left, left + 25), depth=(2, 8))] = 40
   ...     data = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   ...     lines[name] = wx.ERT().fit(data)
   >>> figure = wx.plot_lines(lines)
   >>> figure.savefig("lines.png")  # doctest: +SKIP

Choose the arrangement
----------------------

``columns`` is the number of sections in each row. For six lines:

.. list-table::
   :header-rows: 1
   :widths: 24 26 50

   * - ``columns``
     - Page
     - When
   * - ``1``
     - 6 rows
     - A detailed look, or a report on a vertical page
   * - ``2``
     - 3 rows of 2
     - A usual page
   * - ``3``
     - 2 rows of 3
     - A slide, or a wide screen
   * - ``"auto"``
     - 3 rows of 2
     - One column up to 4 lines, two up to 10, three for more

Choose the legend
-----------------

- ``legend="each"``, the usual choice, writes the scale of colors under each section. A section can then be cut out and used alone.
- ``legend="one"`` writes it once, at the bottom. The sections are closer to each other, as in the figure above, and the page is
  shorter: 13.6 inches instead of 16.4 for five lines with hills.

Other choices
-------------

- ``kind`` draws another view, such as ``"ip"``, ``"phase"``, ``"coverage"`` or ``"misfit"``. All the lines must have it.
- ``levels`` are the limits between the colors. Give the same ones to compare with another site or another year.
- ``same_colors=False`` takes the colors of each line from its own values. Details of a weak line appear, but you can no longer
  compare the colors of two lines.
- ``same_scale=False`` stretches a short line to all the width.

.. tip::

   With hills, the distances are on the ground only. ``wx.option_context(section_ticks=True)`` adds the small ticks of the elevations,
   as in the figure above. See :ref:`guide-ert-blocks`.

A page does not show where the lines are. To see them at their places, use :ref:`guide-view3d`. In SBC, the
button **Compare** makes the same page: see :ref:`app-compare`.

.. code-dropdown:: /../scripts/generate_user_guide_ert_lines.py
   :language: python
   :title: View the script of the figure on this page
