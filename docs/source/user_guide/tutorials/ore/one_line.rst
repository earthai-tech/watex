.. _tutorial-ore-line:

One line, from the measurements to the kinds of ground
======================================================

Read the lines
--------------

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> places = pd.read_csv("electrodes.csv")
   >>> lines = {
   ...     name: (wx.read_ert(f"{name}.csv", topography=path), path)
   ...     for name, path in places.groupby("line")
   ... }
   >>> len(lines), sum(len(survey) for survey, path in lines.values())
   (9, 3402)

Clean them first
----------------

The IP is a small signal, so one bad contact can spoil a section. This is ``L7`` as it was measured:

.. figure:: /images/tutorials/ore/L7_raw.png
   :alt: Resistivity and chargeability of L7. The chargeability has random spots everywhere.
   :align: center
   :width: 90%

   ``L7`` without cleaning. The resistivity can still be read, but not the chargeability.

:class:`~watex.DataProcessor` finds the bad electrode, and the chargeabilities far from their neighbors:

.. code-block:: pycon

   >>> def clean(survey):
   ...     work = wx.DataProcessor().fit(survey)
   ...     work.apply("bad_electrodes")
   ...     work.apply("ip_spikes")
   ...     return work.data_
   >>> clean_lines = {
   ...     name: (clean(survey), path)
   ...     for name, (survey, path) in lines.items()
   ... }
   >>> len(lines["L7"][0]), len(clean_lines["L7"][0])
   (378, 321)

The electrode at 220 m had a bad contact, and 55 measurements used it. The other lines lose less than ten measurements each.

Invert the line
---------------

.. code-block:: pycon

   >>> ip = wx.IP().fit(clean_lines["L7"][0])
   >>> ax = ip.plot(["section", "ip", "ore"], title="L7")

.. figure:: /images/tutorials/ore/L7_kinds.png
   :alt: Resistivity, chargeability and kinds of ground of L7, under the hill.
   :align: center
   :width: 90%

   ``L7`` after the cleaning. From top to bottom: resistivity, chargeability, and kinds of ground.

Read the three sections together:

- **Near 280 m**, the ground is polarized and its resistivity is only a little lower. This is what disseminated sulfides do.
- **Near 500 m**, the ground is very conductive, and also a little polarized. Massive sulfides do this, but graphite and clay too.
- **At the top**, the cover is conductive without polarization. It is weathered rock.

The kinds use limits taken from the section itself. :ref:`guide-ip-ore-kinds` explains them, and how to change them when boreholes are known.
