.. _tutorial-landslide-sections:

Sections and maps in 3D
=======================

Give :class:`~watex.View3D` each model with the path of its line. The path is the table of the electrodes:

.. code-block:: pycon

   >>> import warnings
   >>> import pandas as pd
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> electrodes = pd.read_csv("electrodes.csv")
   >>> lines = {}
   >>> for name, places in electrodes.groupby("line"):
   ...     survey = wx.read_ert(f"{name}.csv").with_electrodes(places)
   ...     lines[name] = (wx.ERT().fit(survey), places)
   >>> view = wx.View3D(lines)
   >>> view
   View3D(4 lines, 3 crossings, 0 boreholes)
   >>> ax = view.plot()

In a window or a notebook with ``%matplotlib widget``, drag the figure to turn it, and use the wheel to enlarge it. The elevations come from the models.

Lines that cross
----------------

.. code-block:: pycon

   >>> view.crossings[["line", "x", "other", "other_x"]].round(1)
     line      x other  other_x
   0   L1   29.8    L2      5.5
   1   L1   74.6    L3     15.1
   2   L1  113.3    L4      5.6
   >>> view.block.crossings[["line", "other", "factor"]].round(1)
     line other  factor
   0   L1    L2     3.4
   1   L1    L3     1.4
   2   L1    L4     1.7

Two lines measured the same ground where they cross, so their colors must agree. ``factor`` is their usual difference. ``L3`` and ``L4`` agree with ``L1`` well enough.
``L2`` does not: its ground is two to five times as conductive, at all the depths that both lines see.

.. figure:: /images/tutorials/landslide/crossing.png
   :alt: Resistivity against depth at the three crossings. The two curves are close at L3 and L4 and far apart at L2.
   :align: center
   :width: 100%

   Resistivity under each crossing, from the two lines.

The files do not say why. The electrodes of ``L1`` are 2 m apart, so it sees the first metre badly. The two lines can also have been measured on different days, before and after a rain.
In your own survey, go back to the crossing and measure it again on the same day. Here, do not use the resistivity around ``L2`` as a number.

Maps at some depths
-------------------

The same lines can be cut at a depth, to see how a zone continues from one to the next:

.. code-block:: pycon

   >>> ax = view.plot("slices", depths=[1, 2, 3, 4])

.. figure:: /images/tutorials/landslide/maps.png
   :alt: Four maps one over the other, from 1 to 4 m deep. The upper half of the slope becomes blue from 2 m.
   :align: center
   :width: 100%

   Resistivity at four depths under the ground. The black lines are the four lines of electrodes.

The upper half of the slope is conductive from 2 m down, and the lower half stays resistive. The change is near ``L3``, at 75 m on ``L1``.

Colors exist on the whole map, but the ground was measured only under the lines. WATex hides each line in turn and finds it again from the others:

.. code-block:: pycon

   >>> round(view.block.factor, 1)
   2.2
   >>> print(view.block.log[-1])
   A hidden line is found from the others within a factor 2.2 only. The block is not reliable between the lines: add lines.

With four lines and only one that joins the others, the maps are a picture to discuss, not values to use. The three short lines reach only 4 or 5 m, so deeper maps would show ``L1`` alone.

.. admonition:: A better plan for maps

   For maps that you can trust, measure at least three parallel lines and two across them. The distance between two lines should not be more than two or three times the depth of the target.
   The :ref:`block tutorial <tutorial-quarry-block>` uses such a plan.

A page for everyone
-------------------

``save`` writes a picture, or one web page:

.. code-block:: pycon

   >>> file = view.save("sections.png")
   >>> file = view.save("sections.html", title="Fengjiaping landslide")

The page is one file. It works without internet and without WATex, on a computer or a phone, so you can send it by mail with the report. Try it here:

.. raw:: html

   <iframe class="wx-view3d" src="../../../_static/view3d/landslide.html" title="The four lines in 3D" loading="lazy"></iframe>

:ref:`guide-view3d` has all the options: boreholes, faults, roads, the lines to show and the angle.
