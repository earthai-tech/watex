.. _guide-profiling-shapes:

ERP: Shape and type of the anomaly
==================================

Two profiles can have the same lowest resistivity and tell two different stories: one crosses a
fracture, the other enters a wide plane of clay. The letters in ``shape`` and ``type`` keep this
difference. This page shows a simulated curve for each letter, and when a letter should be doubted.

The shape describes the curve near the station, and the type describes the size of the zone and the two
sides of the line. For several lines, see the :ref:`map of the shapes <guide-profiling-several-lines>`.

The seven shapes
----------------

.. figure:: /images/user_guide/profiling_shapes.png
   :alt: Seven simulated profiles, named V, U, H, W, C, K and M.
   :align: center
   :width: 100%

   One simulated profile for each shape, as WATex names it. The band is the anomaly and the triangle is
   the station to drill.

.. list-table::
   :header-rows: 1
   :widths: 12 44 44

   * - Shape
     - What the curve does
     - What it can be
   * - ``V``
     - One sharp minimum
     - A narrow fracture zone
   * - ``U``
     - One round minimum
     - A wider weathered zone
   * - ``H``
     - A flat bottom, steep sides
     - A wide zone with clear limits
   * - ``W``
     - Several minima between two shoulders
     - Fractures close to each other
   * - ``C``
     - A step, with one shoulder
     - A contact with another rock
   * - ``K``
     - A step with several minima
     - A contact with a broken side
   * - ``M``
     - A dip on top of a high
     - A resistive body, broken in its middle

The last column gives a first idea, not a proof. Other grounds can give the same curve.

.. note::

   The shapes and types come from the drawings of Kouadio et al. (2022). The numbers that turn a drawing
   into a rule, such as "four times the distance between two electrodes", were chosen for WATex.

Effect of the noise
-------------------

Draw a ``V`` and a ``K``, add 5 percent of noise two hundred times, and count the answers:

.. code-block:: pycon

   >>> from collections import Counter
   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> x = np.arange(0, 300, 10.0)
   >>> curves = {
   ...     "V": ([0, 110, 150, 190, 290], [1000, 1000, 300, 1000, 1000]),
   ...     "K": (
   ...         [0, 100, 130, 160, 190, 290],
   ...         [1000, 1000, 300, 550, 320, 400],
   ...     ),
   ... }
   >>> rng = np.random.default_rng(0)
   >>> for name, (place, value) in curves.items():
   ...     found = Counter()
   ...     for _ in range(200):
   ...         rho = np.interp(x, place, value)
   ...         rho = rho * np.exp(rng.normal(0, 0.05, x.size))
   ...         line = pd.DataFrame({"station": x, "resistivity": rho})
   ...         erp = wx.ResistivityProfiling().fit(line)
   ...         found[erp.shape_] += 1
   ...     print(name, dict(found))
   V {'V': 199, 'U': 1}
   K {'K': 171, 'C': 14, 'W': 7, 'V': 8}

The simple shape is safe. The ``K`` is less sure, because it depends on a small bump between two minima.

Anomaly at the end of a line
----------------------------

The first line of Gbalo has its lowest value at the first station:

.. code-block:: pycon

   >>> line = wx.datasets.load_gbalo(line=1)
   >>> erp = wx.ResistivityProfiling().fit(line)
   >>> erp.station_, erp.shape_, erp.sfi_
   (0.0, 'C', 0.0)
   >>> print(erp.fit_log_[-1])
   The drilling station is at the end of the line, so the anomaly may continue. Extend the line.

The ``C`` here does not say that there is a contact. It says that one side was not measured. An ``sfi`` of 0
has the same reason. Do not give these values to a model: extend the line first.

The four types
--------------

The type looks at the size of the zone and at the two sides of the line:

.. figure:: /images/user_guide/profiling_types.png
   :alt: Four simulated profiles, named NC, EC, CP and CB2P.
   :align: center
   :width: 100%

   One simulated profile for each type, as WATex names it. The arrow is the width of the zone, and the
   dashed lines are the levels that decide.

.. list-table::
   :header-rows: 1
   :widths: 12 44 44

   * - Type
     - What the curve does
     - What it can be
   * - ``NC``
     - Narrow conductive zone: no wider than four times the distance between two stations
     - A fracture zone
   * - ``EC``
     - Extensive conductive zone: wider than that
     - A thick weathering, or a wide broken zone
   * - ``CP``
     - Conductive plane: as wide, but the lower shoulder is less than 1.5 times the minimum
     - A clay cover, or a small change of the ground
   * - ``CB2P``
     - Contact between two planes: the median of one side is at least twice that of the other
     - The limit between two rocks

WATex checks ``CB2P`` first, then the width, then the shoulder. So a sharp ``V`` can have the type
``CB2P``: the shape looks near the station, and the type looks at the whole line.

Width is counted in electrode distances, so the same ground can be ``NC`` with stations every 20 m and ``EC`` with stations every
10 m. Keep one spacing in a campaign, or the types of two villages cannot be compared.
:ref:`guide-profiling-line` shows what else the spacing changes.

.. code-dropdown:: /../scripts/generate_user_guide_profiling_shapes.py
   :language: python
   :title: View the script of the figure on this page
