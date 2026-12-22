.. _cli-campaign:

A campaign in the terminal
==========================

.. rst-class:: wx-app-lead

From the files of four villages to the order in which to drill them, with five commands.

The files
---------

.. code-block:: console

   $ watex example campaign bagoue
   Written: 10 files in bagoue

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - File
     - What it holds
   * - ``profiles/``
     - One resistivity profile for each village
   * - ``soundings/``
     - One sounding for each village
   * - ``places.csv``
     - The rock under each village
   * - ``known.csv``
     - 411 boreholes of Bagoue, with their flow

The boreholes are real, and the four villages are **simulated**. Arrange your own files in the same way,
with the name of the site as the name of the file.

Check one file of each kind
---------------------------

.. code-block:: console

   $ watex check erp bagoue/profiles/Village_A.csv
   21 rows, read as erp
    station  resistivity
        0.0        601.0
       10.0        599.0
       20.0        605.0
       30.0        601.0
       40.0        596.0

The names of the columns and the first values are right, so the other profiles, which come from the same
instrument, will be read in the same way.

Look at each profile
--------------------

A table hides a bad station, and a figure does not:

.. code-block:: console

   $ watex erp bagoue/profiles/Village_A.csv --figure Village_A.png
   Electrical resistivity profiling
     station      120 m
     resistivity  321 ohm.m
     power        100 m
     magnitude    282 ohm.m
     shape        V
     type         EC
     sfi          1.365
   Written: Village_A.png

.. figure:: /images/cli/campaign_Village_A.png
   :alt: Resistivity profile of Village A with a wide anomaly.
   :align: center
   :width: 100%

   The profile of Village A. The anomaly is wide, and no station is alone.

:ref:`cli-many-files` draws them all with one command.

Join the surveys
----------------

The boreholes of ``known.csv`` were described with the numbers of watex 0.3, so the villages need the
same numbers. This is what ``--method watex1`` does:

.. code-block:: console

   $ watex collect sites.csv --erp "bagoue/profiles/*.csv" --ves "bagoue/soundings/*.csv" --sites bagoue/places.csv --method watex1
   4 sites, 14 columns
        site  resistivity  power  magnitude shape type   sfi  resistivity_1
   Village_A          321     60        212     U   CP 1.386          251.3
   Village_B          552     60         56     V   CP 1.347            253
   Village_C          185     60        173     U   CP 1.392          251.8
   Village_D          496     60        103     U   CP 1.352          246.7
   Written: sites.csv

.. important::

   Known and new sites must be measured in the same way. A ``power`` of the new method compared with
   a ``power`` of the old one gives a wrong order, without any error.

Rank the villages
-----------------

.. code-block:: console

   $ watex rank bagoue/known.csv --candidates sites.csv --features power --features magnitude --features shape --features type --features geology --random-state 0 --table order.csv --figure order.png
   Groundwater exploration
     n_boreholes     411
     score           0.8831
     real_coverage   0.91
     interval_width  1.867
     (note: Column 'borehole' was read as 'site'. The model was tested in areas
      of 16.1 km.)

              rank  chance  flow  low  high caution
   site
   Village_A     1    0.67  1.56 0.53  2.58
   Village_C     2    0.53  1.29 0.37  2.22
   Village_D     3    0.37  1.06 0.23  1.90
   Village_B     4    0.05  0.49 0.00  1.10
   Written: order.csv
   Written: order.png

.. figure:: /images/cli/campaign_order.png
   :alt: Expected flow of four villages with wide intervals.
   :align: center
   :width: 100%

   Village A first, Village B last. The intervals are wide.

Village A comes first. Village B has little chance to pass 1 m³/h, so look for another place there before
you drill. The intervals of A, C and D overlap, so their order is only a preference.
The chances can change by a few hundredths with another version of scikit-learn.

The layers of the soundings are not used here, because ``known.csv`` does not have them. They still help
to choose the depth of each borehole.

.. seealso::

   :ref:`guide-exploration` explains the model, and :ref:`guide-exploration-budget` how many boreholes
   to drill.
