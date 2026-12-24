.. _tutorial-ip-water-section:

Two hollows in the resistivity
==============================

Read and clean the line
-----------------------

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> hills = pd.read_csv("topography.csv")
   >>> line = wx.read_ert("line.csv", topography=hills)
   >>> work = wx.DataProcessor().fit(line)
   >>> step = work.apply("bad_electrodes")
   >>> step = work.apply("ip_spikes")
   >>> print(work.summary())
   Data processing
     n_data      504
     n_rejected  72
     (note: Electrode(s) at 250 m: 64 value(s) rejected. 8 spike(s) of 512 values rejected.)

The electrode at 250 m had a bad contact, and 8 chargeabilities were far from their neighbors.

Invert the line
---------------

One command gives the resistivity and the chargeability, under the true ground surface:

.. code-block:: pycon

   >>> ip = wx.IP().fit(work.data_)
   >>> bool(ip.misfit_ < 4), bool(ip.ip_misfit_ < 1)
   (True, True)
   >>> ax = ip.plot("section", title="Resistivity alone")

.. figure:: /images/tutorials/ip_water/ert.png
   :alt: Resistivity under a small hill, with two blue hollows in red rock.
   :align: center
   :width: 85%

   Two hollows in the granite, near 150 m and near 330 m.

With this figure alone, the best place seems to be the left hollow, because it is the wider one. It is the wrong place.
