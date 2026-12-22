.. _guide-profiling:

Choose a drilling point on a profile
====================================

In hard rock, water is found where the rock is weathered or fractured. These
places conduct the current better than the fresh rock around them, so a line of
resistivity measurements crosses them as a low. An electrical resistivity
profile (:term:`ERP`) moves the same four electrodes along the line. The depth
that they see stays nearly the same, and only the position changes.

:class:`~watex.ResistivityProfiling` finds the most conductive station and
describes the :term:`conductive anomaly` around it. The example is the third
line of Gbalo, in the north of Ivory Coast: 15 stations, one every 10 metres.

.. code-block:: pycon

   >>> import watex as wx
   >>> line = wx.datasets.load_gbalo(line=3)
   >>> erp = wx.ResistivityProfiling().fit(line)
   >>> print(erp.summary())
   Electrical resistivity profiling
     station      360 m
     resistivity  500 ohm.m
     power        40 m
     magnitude    1130 ohm.m
     shape        V
     type         NC
     sfi          1.205

.. dropdown:: Origin of the data
   :animate: fade-in
   :color: secondary

   The Gbalo lines were measured with a Schlumberger array for the National
   Drinking Water Supply Program of Ivory Coast (PNAEP), 2012-2014. They are
   used in Kouadio et al. (2022), *Water Resources Research*,
   `doi:10.1029/2021WR031623 <https://doi.org/10.1029/2021WR031623>`__.

The resistivity falls to 500 ohm.m at 360 m, while half of the stations are above
1380 ohm.m. The other lines describe this low:

- ``power`` is its width, here 40 m. A wide low is a wide weathered zone.
- ``magnitude`` is the difference between its highest and lowest resistivity.
- ``shape`` compares it with letters. A ``V`` has one sharp minimum.
- ``type`` puts it in its place on the line. ``NC`` is a narrow conductive zone,
  no wider than four times the distance between two electrodes. :ref:`guide-profiling-shapes`
  explains every letter.
- ``sfi``, the :term:`pseudo-fracturing index`, goes from 0 to 1.41. The largest
  value belongs to an anomaly with two equal sides.

These five numbers are the features that later predict a flow, in
:ref:`guide-learning`. :eq:`eq-sfi` gives the formula of ``sfi``.

A place where you cannot drill
------------------------------

The best station of the curve may be under a road, a house or a waste site.
Give these places in ``constraints``. WATex keeps a distance from them, three
times the distance between two stations unless you set ``buffer``:

.. code-block:: pycon

   >>> erp = wx.ResistivityProfiling(constraints={360: "waste site"})
   >>> erp = erp.fit(line)
   >>> erp.station_, erp.resistivity_
   (320.0, 930.0)
   >>> print(erp.fit_log_[0])
   Station 360 is more conductive, but it is within 30 m of a constraint.

.. figure:: /images/user_guide/profiling_gbalo_constraint.png
   :alt: The profile of Gbalo twice. The drilling station is 360 m, then 320 m.
   :align: center
   :width: 85%

   The same line without a constraint (top) and with a waste site at 360 m
   (bottom). The band is the anomaly, and the triangle is the station to drill.

The second choice has a higher resistivity, 930 against 500 ohm.m, and a
smaller magnitude. It is the best place that is left, not a place as good as the
first one. ``fit_log_`` keeps the reason, so that you can put it in a report.

Your own station and your own file
----------------------------------

If the drilling point is already decided, give it with ``station``. WATex then
describes the anomaly around it, even if a better one exists elsewhere. A file
is read in the same call, and the usual names of the columns are recognized:

.. code-block:: pycon

   >>> import pandas as pd
   >>> field = pd.DataFrame(
   ...     {"pk": line["station"], "rho": line["resistivity"]}
   ... )
   >>> erp = wx.ResistivityProfiling(station=420).fit(field)
   >>> erp.shape_, erp.power_
   ('V', 40.0)
   >>> erp.fit_log_
   ["Column 'rho' was read as 'resistivity'.", "Column 'pk' was read as 'station'."]

Instead of ``field``, write the path of a CSV or Excel file. The log tells which
columns were used. Check it once for each new kind of file.

.. note::

   Results made with WATex 0.3 use another way to measure the anomaly, always
   60 m wide with stations every 10 m. ``method="watex1"`` gives the same
   numbers again, for a model that was trained on them.

.. warning::

   A profile sees one depth only. A low can be a wet fracture, but also a
   pocket of clay near the surface. Follow it with a
   :ref:`sounding <guide-sounding>` at the chosen station, or with a
   :ref:`section <guide-ert>` across it, before you drill.

Go further
----------

.. toctree::
   :maxdepth: 1

   profiling_shapes
   profiling_line

.. code-dropdown:: /../scripts/generate_user_guide_profiling.py
   :language: python
   :title: View the script of the figure on this page
