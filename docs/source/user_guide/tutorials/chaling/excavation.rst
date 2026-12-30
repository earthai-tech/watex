.. _tutorial-chaling-excavation:

Results of the excavation
=========================

After the survey, the membrane was found and repaired. The paper gives the result in its Figure 10, on line G2010. The seven steps before
this page did not use it, so it is a fair test of the study.

Excavated part of G2010
-----------------------

Read on the figure of the paper:

- the ground was opened from about 135 to 176 m along the line;
- the membrane was torn at 15 m depth, near 149 m;
- below the tear, the leachate had spread to both sides, mostly toward the end of the line.

Compare it with our section, for the ground between 11 and 27 m:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> sections = pd.read_csv("sections.csv")
   >>> one = sections[(sections["line"] == "G2010") & sections["depth"].between(11, 27)]
   >>> parts = {"before": (100, 135), "tear": (145, 153), "rest": (153, 176), "after": (200, 240)}
   >>> for name, (start, end) in parts.items():
   ...     rho = one.loc[one["x"].between(start, end), "resistivity"]
   ...     print(f"{name:7} {start} to {end} m: {np.exp(np.log(rho).mean()):.0f} ohm.m")
   before  100 to 135 m: 35 ohm.m
   tear    145 to 153 m: 269 ohm.m
   rest    153 to 176 m: 4 ohm.m
   after   200 to 240 m: 39 ohm.m

.. figure:: /images/tutorials/chaling/excavation_section.png
   :alt: Section of G2010 with the excavated part and the tear.
   :align: center
   :width: 95%

   Our section of G2010. The black line is 100 ohm.m. The frame and the cross were read on Figure 10 of the paper, within a few metres.

.. figure:: /images/tutorials/chaling/excavation_map.png
   :alt: The trough and the excavated part of G2010 on a satellite image.
   :align: center
   :width: 90%

   The trough, the excavated part of G2010 and the point that we proposed.

What was right
--------------

- **The place.** Zone 2 of the report and our trough are on the leak. The trough was a leak, and not only an old valley full of waste.
- **The depth.** The tear is at 15 m. Our test showed that the data need a conductive body down to 20 or 25 m.
- **The first line.** G2010 was the line to open first.

What was not exact
------------------

The proposed point, at 175 m, is on the edge of the excavation, about 25 m from the tear. It is the place with the lowest resistivity, so the place
with the most leachate. The tear is at the edge of the trough, where the section shows a narrow resistive ridge.

.. tip::

   Resistivity shows where the leachate is, and not where it came through. Open the ground from the edge of the conductive body, and not
   only at its center.

What is still open
------------------

- **Zone 1.** The paper draws one leakage zone that also reaches the 3000 lines, but its table of validation has only G1020, G1040, G2010 and G2030.
  So our answer does not change: these lines can neither prove nor exclude zone 1.
- **The 1000 lines.** The excavation confirms the leak near them. It does not say that their sections are exact.
- **MADF.** The tear, near 149 m, is between the two strongest zones of :doc:`votes`: one ends at 144 m, 13 m deep, and the other starts at 164 m, 18 m
  deep, inside the excavated part. The paper finds 88 percent of the leakage zone with MADF, and 68 percent with the resistivity section alone. We did not
  repeat this test, because the drawing of the zone is not in the files.

.. figure:: /_static/home/place-chaling-check.webp
   :alt: MADF section of G2010, with the torn membrane between two blue zones and the proposed point at 175 m.
   :align: center
   :width: 85%

   The MADF section of G2010, in blue where the ground is unusual, with the point that we proposed and the tear that the digging found.
