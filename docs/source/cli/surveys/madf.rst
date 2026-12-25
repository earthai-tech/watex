.. _cli-madf:

watex madf: unusual parts of a line
===================================

.. rst-class:: wx-app-lead

Find the zones of a line that differ from the usual ground, such as a leak under a landfill.

First run
---------

.. code-block:: console

   $ watex example madf line.csv
   Written: line.csv
   $ watex madf line.csv --target low --random-state 0 --view all --figure all.png --table points.csv
   MADF, unusual parts of a line
     n_points     592
     n_anomalies  43
     n_zones      1
     threshold    0.5066
     youden       0.9856
     sensitivity  1
     specificity  0.9856
     (note: The section was found with the usual settings of ERT, with a misfit
      of 2.9 %. Give a fitted ERT to choose them.)
    x_from   x_to  depth_from  depth_to  points  score  resistivity  ratio
    103.75 148.75        9.33     23.48      43    0.6        26.51   0.39
   Written: points.csv
   Written: all.png

The example is **simulated**: 12 m of waste on a membrane, over a rock. The leachate went through the membrane and is under it, between 105 and
150 m.

.. figure:: /images/cli/madf_all.png
   :alt: Resistivity section, above the MADF section with one zone.
   :align: center
   :width: 100%

   Above, the resistivity. Below, the score from 0 (usual) to 1 (unusual). The red points are the anomalies.

The last lines of the answer are the zones, the strongest first: their limits (m), their number of points, their mean score, their resistivity (ohm.m), and its
``ratio`` to the usual resistivity at the same depth.

What the command does
---------------------

1. It finds the section, as :ref:`watex ert <cli-ert>` does. With ``--source measured``, it takes the measurements as they are.
2. It compares each point with the usual resistivity of its depth.
3. Three detectors say how unusual each point is. The score is their mean.
4. It finds the threshold that agrees best with the points that two detectors call unusual, and joins the anomalies that touch.

Give the same ``--random-state`` to get the same result at each run.

What you look for
-----------------

``--target low`` suits leachate, water and clay, and ``--target high`` a cavity, a dike or gravel. Without it, both are marked.

The threshold is found from the votes. Give your own one to mark more ground, or less:

.. code-block:: console

   $ watex madf line.csv --target low --random-state 0 --threshold 0.35
   MADF, unusual parts of a line
     n_points     592
     n_anomalies  97
     n_zones      1
     threshold    0.35
     youden       0.8887
     sensitivity  1
     specificity  0.8887
     (note: The section was found with the usual settings of ERT, with a misfit
      of 2.9 %. Give a fitted ERT to choose them.)
    x_from   x_to  depth_from  depth_to  points  score  resistivity  ratio
    101.25 153.75        6.38     30.78      95   0.51         25.8   0.45

The zone is larger, and its mean score is lower. Look at the figure before you choose.

Options
-------

.. cli-options:: madf

The same in Python
------------------

.. code-block:: python

   import watex as wx

   madf = wx.MADF(target="low", random_state=0).fit("line.csv")
   print(madf.summary())
   madf.zones_           # the zones
   madf.table_           # one row for each point
   madf.plot("all")

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``The detectors never agree on a point that counts``
     - The line may have no anomaly. Try ``--contrast 1`` to see the small changes.
   * - ``... of the points are anomalies, which is too much to be unusual``
     - Choose a ``--target``, or reduce ``--share``.
   * - ``All the points have the same resistivity``
     - Look at the file with ``watex check madf line.csv``.

.. seealso::

   :ref:`guide-madf` explains the method and its limits. Learning on a clean line to predict the others needs Python:
   :ref:`guide-madf-predict`.
