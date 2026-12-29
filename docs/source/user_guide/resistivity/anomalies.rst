.. _guide-madf:

MADF: Unusual parts of a line
=============================

Where is the leak under a landfill? The section of :ref:`ERT <guide-ert>` shows all the ground, and the eye must find what is not usual in it.
:class:`~watex.MADF`, the multifaceted anomaly detection framework, does this search with three detectors of machine learning, and draws its answer as a
section. It was made for the leachate of a landfill, and it can look for any zone that differs from its surroundings: a fracture with water, a
pocket of clay, or a buried channel.

.. figure:: /images/user_guide/madf_landfill.png
   :alt: Resistivity section of a landfill, above its MADF section where the leak is blue and yellow on a gray ground.
   :align: center
   :width: 100%

   A simulated landfill. Above, the resistivity. Below, the MADF section: gray for the usual ground, colors for the unusual one, a thick line around
   the anomalies, and red points on them. The dashed frame is the true place of the leachate.

.. seealso::

   :ref:`app-madf` does the same without code, in SBC.

.. paper:: Liu et al. (2024)
   :doi: 10.1016/j.jenvman.2024.122130

   Liu, R., Jiang, S., Ou, J., Kouadio, K. L., Xiong, B. (2024). Multifaceted anomaly detection framework for leachate monitoring in landfills.
   *Journal of Environmental Management*, **368**, 122130.

From the resistivity to the score
---------------------------------

Each point :math:`i` of the section is described by three numbers: how its resistivity :math:`\rho_i` (ohm.m) differs from the usual one
:math:`\rho_u` of its depth, and how this difference changes from the point above and to the point on the right:

.. math::
   :label: eq-madf-features

   r_i = \ln \frac{\rho_i}{\rho_u(z_i)}, \qquad
   \Delta_v = r_i - r_{above}, \qquad
   \Delta_h = r_i - r_{right}

The usual resistivity is the median of the points at the same depth :math:`z_i`. Without it, a layer that is the same everywhere would look unusual.

Three detectors then say how strange these three numbers are:

- the **isolation forest** (``forest``) cuts the points at random: a strange point is alone after few cuts;
- the **one-class SVM** (``svm``) draws a border around most of the points, and measures how far each one is from it;
- the **local outlier factor** (``neighbors``) compares the density of the points around each one with that of its neighbors.

Each score :math:`A_m` is brought between 0 and 1, and the MADF score is their mean:

.. math::
   :label: eq-madf-score

   A_{MADF}(i) = \frac{1}{3} \sum_{m=1}^{3} \frac{A_m(i) - \min A_m}{\max A_m - \min A_m}

Each detector also votes for its most unusual points, 10 percent of them (``share``). The threshold of the score is the one that agrees best with the points
that have two votes or more. This agreement is Youden's index, ``youden_``:

.. math::
   :label: eq-madf-youden

   J = sensitivity + specificity - 1

.. figure:: /images/user_guide/madf_detectors.png
   :alt: Sections of the isolation forest, the one-class SVM and the local outlier factor, above the MADF section.
   :align: center
   :width: 100%

   The three detectors on the same line, and their mean. A zone that only one of them finds becomes weak in the mean.

Find a leak
-----------

The landfill has 12 m of waste on a membrane, over a rock. The membrane is torn near 123 m, and the leachate has spread under it. The leachate conducts the
current, so ``target="low"`` keeps only the low resistivities:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("wenner", n_electrodes=48, spacing=5, dipoles=range(1, 15))
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(300)
   >>> rho[mesh.box(depth=(0, 12))] = 30
   >>> rho[mesh.box(depth=(12, 13.5))] = 3000
   >>> clean = wx.Ground2D(mesh, rho).simulate(plan, random_state=2)
   >>> rho[mesh.box(x=(120, 126), depth=(11, 14))] = 8
   >>> rho[mesh.box(x=(105, 150), depth=(13.5, 28))] = 8
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=1)
   >>> ert = wx.ERT().fit(line)
   >>> madf = wx.MADF(target="low", random_state=0).fit(ert)
   >>> madf.zones_.round(1)[["x_from", "x_to", "depth_from", "depth_to", "ratio"]]
         x_from   x_to  depth_from  depth_to  ratio
   zone
   1      103.8  148.8         9.3      23.5    0.4

There is one zone, at the right place along the line. ``ratio`` says that its resistivity is 0.4 times the usual one. It starts 4 m too high, because an
inversion spreads a body around it. ``madf.plot("all")`` draws the first figure of this page, and ``table_`` has the scores of each point.

``fit`` also takes a file or a survey, which it inverts with the usual settings, and a table with ``x``, ``depth`` and ``resistivity`` from
another program. Give a fitted :class:`~watex.ERT` when you can, because you have then checked it.

.. _guide-madf-read:

Read the section
----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - On the figure
     - What it says
   * - Gray
     - The usual ground of this line, at this depth
   * - Blue, then yellow and red
     - More and more unusual. The color does not say if the ground is wet or dry: look at the resistivity above it
   * - Thick black line
     - Limit of the anomalies: the score is the threshold, which the title gives
   * - Red points
     - The points above the threshold. Some are outside of the thick line, because the drawing is smooth and the points are not
   * - Blue without a thick line
     - Unusual, but less than the rest. Do not ignore it: see :ref:`guide-madf-fracture`

Read it in this order: the resistivity first, then where MADF puts its thick line, then ``zones_`` for the sizes and the depths.

.. _guide-madf-real:

Is a zone real?
---------------

We hid one conductive body in each of 48 simulated lines, at several depths and widths. MADF found the body in 30 of them. It also drew 28 zones where there was
nothing. Their size tells them apart:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Zone
     - Usual number of points
     - All of them
   * - On the body
     - 36
     - 27 of 30 have 12 points or more
   * - Where there is nothing
     - 2
     - None has more than 8, and 24 of 28 have 2

So look at ``points`` in ``zones_`` before anything else. A zone of two or three points near the surface is most often an effect of the noise. Another ``random_state`` does not show it:
these small zones come back each time, because they are in the data.

Then check three things for a large zone:

1. **The data see it.** ``ert.plot("coverage")`` must not be low there.
2. **The measurements agree.** ``ert.plot("misfit")`` must not have a line of bad points above it.
3. **Something else says the same**: a crossing line, IP, a sounding or a borehole.

Depth and size of what it finds
-------------------------------

The same 48 lines are 235 m long, with an electrode each 5 m. The body is 12 m thick and conducts much more than the rock. The table has how often it is
the strongest zone:

.. list-table::
   :header-rows: 1
   :widths: 28 18 18 18 18

   * - Top of the body
     - 5 m wide
     - 10 m wide
     - 20 m wide
     - 40 m wide
   * - 6 m
     - 3 of 3
     - 3 of 3
     - 3 of 3
     - 3 of 3
   * - 10 m
     - 2 of 3
     - 3 of 3
     - 3 of 3
     - 3 of 3
   * - 15 m
     - none
     - none
     - 3 of 3
     - 3 of 3
   * - 20 m
     - none
     - none
     - none
     - none

A deep body must be wide to be seen, and below about a twelfth of the length of the line, even a wide one was missed. No anomaly does not mean no leak. To look deeper, use a longer
line, and simulate your own case first with :class:`~watex.Ground2D`, as this page does.

.. _guide-madf-fracture:

Look for water in a fracture
----------------------------

In a hard rock, the water is in the fractures, and a pocket of clay conducts the current even better. This line has both:

.. code-block:: pycon

   >>> field = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=5)
   >>> mesh = wx.Mesh2D.from_survey(field)
   >>> rho = mesh.fill(1500)
   >>> rho[mesh.box(depth=(0, 5))] = 150
   >>> rho[mesh.box(depth=(5, 10))] = 400
   >>> rho[mesh.box(x=(70, 80), depth=(10, 60))] = 150
   >>> rho[mesh.box(x=(150, 175), depth=(5, 14))] = 60
   >>> rock = wx.ERT().fit(wx.Ground2D(mesh, rho).simulate(field, random_state=0))
   >>> columns = ["x_from", "x_to", "depth_from", "points", "resistivity"]
   >>> wx.MADF(target="low", random_state=0).fit(rock).zones_[columns].round(0)
         x_from   x_to  depth_from  points  resistivity
   zone
   1      149.0  174.0         4.0      53        151.0

The only zone is the clay. It is so unusual that the fracture looks usual beside it. Lower the threshold to see the second one:

.. code-block:: pycon

   >>> wx.MADF(target="low", threshold=0.3, random_state=0).fit(rock).zones_[columns].round(0)
         x_from   x_to  depth_from  points  resistivity
   zone
   1      146.0  176.0         4.0      70        167.0
   2       66.0   81.0         6.0      22        354.0

.. figure:: /images/user_guide/madf_fracture.png
   :alt: Resistivity and MADF sections with a strong zone on a pocket of clay and a weaker one on a fracture.
   :align: center
   :width: 100%

   With ``threshold=0.3``. The dashed frames are the true places. The strongest zone is the clay, and the borehole must go to the other one.

.. important::

   The strongest anomaly is not the best place to drill. A deep and narrow zone is more often a fracture, and a wide and shallow one is more often clay.
   Before you choose, measure the polarization: :ref:`IP <guide-ip>` separates the two.

Compare with an excavation
--------------------------

When a part of the ground was opened, :meth:`~watex.MADF.check` compares it with the anomalies:

.. code-block:: pycon

   >>> madf.check(x=(105, 150), depth=(13.5, 28)).round(2)
   sensitivity     0.86
   false_alarms    0.02
   youden          0.84
   precision       0.72
   dtype: float64

MADF marks 86 percent of the leachate and 2 percent of the other ground. Only such a test says if the anomalies are real. ``youden_``, without any excavation,
only says that the score agrees with the votes.

.. _guide-madf-predict:

Predict other lines
-------------------

A line beside the landfill shows what is usual. Learn it once, then predict the lines on the landfill:

.. code-block:: pycon

   >>> usual = wx.MADF(target="low", random_state=0).fit(wx.ERT().fit(clean))
   >>> usual.n_anomalies_
   0
   >>> table = usual.predict(ert)
   >>> leak = table["x"].between(105, 150) & table["depth"].between(13.5, 28)
   >>> print(f"{table.loc[leak, 'anomaly'].mean():.0%} of the leachate is marked")
   100% of the leachate is marked
   >>> print(f"{table.loc[~leak, 'anomaly'].mean():.0%} of the other ground is marked")
   21% of the other ground is marked

``usual.plot(data=ert)`` draws this prediction. All the leachate is found, and the marked zone is wider than it, because the reference is a very regular ground: all that is a little
more conductive is new for it. This way is the best one when the leak covers a large part of the line, because the line alone would then call the leachate usual.

.. figure:: /images/user_guide/madf_predict.png
   :alt: MADF section of a clean line, all gray, above that of the landfill with a large zone around the leak.
   :align: center
   :width: 100%

   Above, the line that says what is usual. Below, what is unusual for it under the landfill.

The new line needs the same kind of ground, and nearly the same electrodes. The same way works for two dates: fit the old survey and predict the new one. To
measure the change itself, use :class:`~watex.TimeLapse` (:ref:`guide-monitoring`).

.. _guide-madf-hill:

On a hill
---------

The MADF section follows the topography, as the resistivity section does. Give the elevations to the inversion, because it needs them too:

.. code-block:: pycon

   >>> import pandas as pd
   >>> hill = pd.DataFrame({"x": [0, 60, 100, 160, 235], "elevation": [100, 104, 118, 118, 98]})
   >>> plan = plan.with_topography(hill)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(300)
   >>> rho[mesh.box(depth=(0, 12))] = 30
   >>> rho[mesh.box(depth=(12, 13.5))] = 3000
   >>> rho[mesh.box(x=(120, 126), depth=(11, 14))] = 8
   >>> rho[mesh.box(x=(105, 150), depth=(13.5, 28))] = 8
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=1)
   >>> slope = wx.MADF(target="low", random_state=0).fit(wx.ERT().fit(line))
   >>> slope.zones_.round(1)[["x_from", "x_to", "depth_from", "depth_to"]]
         x_from   x_to  depth_from  depth_to
   zone
   1      106.2  148.8         9.3      30.8
   >>> slope.plot().get_ylabel()
   'Elevation (m)'

.. figure:: /images/user_guide/madf_hill.png
   :alt: Resistivity and MADF sections under a hill, with the elevation on the vertical axis.
   :align: center
   :width: 100%

   The same landfill under a hill. The anomalies follow the ground, and the vertical axis is the elevation.

``zones_`` and ``check`` keep the depth under the surface, as a driller measures it. ``table_`` has the ``depth`` and the ``elevation`` of each point. For a file,
use ``fit("line.dat", topography="hill.csv")``, or ``watex madf line.dat --topography hill.csv``. A table from another program takes ``topography`` too, or its own column
``elevation``, that of each point.

Choice of the settings
----------------------

We tested the choices on ten simulated landfills, each with one leak at another place, depth and size. The table has the chance that a point of the leak
has a higher score than another point: 0.5 is luck, and 1 is perfect.

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 30

   * - Setting
     - Mean
     - Worst line
     - What it says
   * - Usual settings
     - 0.96
     - 0.90
     - Unusual zones of both kinds
   * - ``target="low"``
     - 0.97
     - 0.92
     - Better when you know what you look for
   * - ``tune=10``
     - 0.96
     - 0.92
     - No clear gain, and about 15 times slower
   * - ``contrast=1``
     - 0.95
     - 0.89
     - Small changes near the surface come in
   * - ``background="line"``
     - 0.73
     - 0.58
     - The layers look unusual too
   * - ``source="measured"``
     - 0.72
     - 0.50
     - A fast first look, without inversion
   * - ``-ratio`` alone, no detector
     - 0.99
     - 0.98
     - Enough for one body in regular layers

The last row is a useful reminder. When the layers are regular and there is only one body, the ratio to the usual resistivity shows it as well:
look at ``madf.plot("ratio")`` too. What MADF adds is a threshold, a list of zones, and a comparison with other lines.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 24 20 56

   * - Option
     - Default
     - When to change it
   * - ``target``
     - ``"both"``
     - ``"low"`` for leachate, water or clay; ``"high"`` for a cavity, a dike or gravel
   * - ``source``
     - ``"section"``
     - ``"measured"`` to look at the measurements, for instance for bad ones
   * - ``background``
     - ``"depth"``
     - ``"line"`` when the ground has no layers
   * - ``contrast``
     - 1.2
     - 1.5 when many weak zones appear
   * - ``share``
     - 0.1
     - More when the leak is large: it can not find more than about this part of the line
   * - ``threshold``
     - ``"youden"``
     - A number, such as 0.35, to mark more ground or less; ``"percentile"`` for the 5 percent with the highest scores; ``"cost"`` with ``cost=(1, 5)``
       when a missed point costs five times a false alarm, which changes the result only if the score and the votes disagree
   * - ``clean``
     - none
     - 3 to leave out extreme values first
   * - ``detectors``
     - none
     - Your own settings of a detector, such as ``{"svm": {"nu": 0.05}}``
   * - ``plot(smooth=)``
     - 0.7
     - 0 to see each point, 1.5 for a smoother figure
   * - ``plot(colors=)``
     - gray to red
     - Any colormap of Matplotlib, such as ``"jet"``

To use the choices of the paper: ``MADF(source="measured", background="line", contrast=1, log=False, clean=3, tune=10)``.

When something looks wrong
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - What you see
     - What to do
   * - Most zones have two or three points
     - Use ``contrast=1.5``, and clean the line first with :class:`~watex.DataProcessor`
   * - One zone hides the others
     - Lower the threshold, such as ``threshold=0.3``, or increase ``share``
   * - A layer is marked all along the line
     - Keep ``background="depth"``. If the layer dips, some of it stays: compare with the resistivity
   * - Zones on hard ground, when you look for water
     - ``target="low"``
   * - No anomaly, and a message says that the detectors never agree
     - The line may be usual ground. Look at ``plot("ratio")`` for a weak body
   * - The body covers a third of the line or more
     - Learn the usual ground on a line beside it, with :ref:`predict <guide-madf-predict>`
   * - More than a quarter of the points are anomalies
     - Reduce ``share``

On a real landfill
------------------

.. figure:: /images/tutorials/chaling/madf_tear.png
   :alt: MADF section of line G2010 under a valley, with the torn membrane between two unusual zones.
   :align: center
   :width: 90%

   Line G2010 of the landfill of Chaling. The cross is the tear of the membrane, found by digging, and its place was read on a figure of
   Liu et al. (2024). Elevations: Copernicus DEM GLO-30.

The tear is between the two largest zones: MADF shows where the leachate is, and not the hole through which it came. The tutorial on
:ref:`the landfill of Chaling <tutorial-chaling>` has the whole study, and its comparison with the excavation.

Limits
------

- An anomaly is unusual. MADF does not know if it is a leak, clay, a pipe or a bad electrode. :ref:`IP <guide-ip>` separates clean water from clay, :ref:`guide-target` looks for leachate with both properties, and
  ``ert.plot("misfit")`` shows the bad measurements.
- MADF can not see more than the section does. Where ``ert.plot("coverage")`` is low, its answer is not sure.
- The first points and the last ones have few neighbors, so check a zone at the end of the line twice.

Complete script for your data
-----------------------------

This script finds the unusual zones of one line or more, with or without a clean line as a reference:
``python study_madf.py line1.dat line2.dat --reference clean.dat``. Without files, it uses the ground of this page.

.. code-dropdown:: /../scripts/study_madf.py
   :language: python
   :title: View the script: study_madf.py

.. code-dropdown:: /../scripts/generate_user_guide_madf.py
   :language: python
   :title: View the script of the figures on this page
