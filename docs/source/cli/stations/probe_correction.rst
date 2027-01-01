.. _cli-probe-correction:

watex probe-correction: dirty probes
====================================

.. rst-class:: wx-app-lead

Correct the probes that got dirty or lost their calibration, from the readings of each visit.

First run
---------

.. code-block:: console

   $ watex example station st
   Written: 7 files in st
   $ watex probe-correction st/records.csv --visits st/visits.csv --table corrected.csv --figure probe.png
   Correction of the probes
     visits    6
     adjusted  22696
     removed   0
     (note: 1 message(s) come from a clock that started again, and were removed.
      Their true date is not known. 4 value(s) such as -127 mean that a probe did
      not answer (temperature), and are missing. 20 message(s) came more than
      once, and were joined. WATex supposes that the probes were clean and
      calibrated on the first date of the record. `turbidity`: the largest
      correction is -25.1 %, at the visit of 2026-08-14. `ph`: the largest
      correction is 0.35, at the visit of 2026-07-30. `conductivity`: the largest
      correction is 14 %, at the visit of 2026-06-15.)
                  date     quantity  fouling   drift  total    rating  corrected
   2026-06-15 23:45:00    turbidity   -0.236  0.0384 -0.197      poor       True
   2026-06-30 23:45:00    turbidity   -0.189  0.0406 -0.149      poor       True
   2026-07-15 23:45:00    turbidity   -0.208 -0.0301 -0.238      poor       True
   2026-07-30 23:45:00    turbidity   -0.156  0.0235 -0.132      poor       True
   2026-08-14 23:45:00    turbidity   -0.238 -0.0138 -0.251      poor       True
   2026-08-29 23:45:00    turbidity   -0.208 -0.0186 -0.227      poor       True
   2026-06-15 23:45:00           ph        0    0.12   0.12 excellent      False
   2026-06-30 23:45:00           ph        0    0.31   0.31      good       True
   2026-07-15 23:45:00           ph        0    0.28   0.28      good       True
   2026-07-30 23:45:00           ph        0    0.35   0.35      good       True
   2026-08-14 23:45:00           ph        0    0.31   0.31      good       True
   2026-08-29 23:45:00           ph        0    0.14   0.14 excellent      False
   2026-06-15 23:45:00 conductivity     0.14       0   0.14      fair       True
   2026-06-30 23:45:00 conductivity   0.0992       0 0.0992      good       True
   2026-07-15 23:45:00 conductivity    0.115       0  0.115      fair       True
   2026-07-30 23:45:00 conductivity   0.0798       0 0.0798      good       True
   2026-08-14 23:45:00 conductivity     0.14       0   0.14      fair       True
   2026-08-29 23:45:00 conductivity    0.113       0  0.113      fair       True
   Written: corrected.csv
   Written: probe.png

.. figure:: /images/cli/probe_correction_probe.png
   :alt: The probe before and after the correction.
   :align: center
   :width: 85%

   The probe before and after the correction, with the visits.

The visits have the columns ``date``, ``quantity``, ``before``, ``after``, ``standard`` and ``reading``.

Options
-------

.. cli-options:: probe-correction

The same in Python
------------------

.. code-block:: python

   import watex as wx

   probe = wx.ProbeCorrection().fit("st/records.csv", "st/visits.csv")
   probe.corrected_

.. seealso::

   :ref:`guide-probe-correction` explains what to write at a visit.
