.. _tutorial-chaling-leaks:

Base of the waste
=================

Now join the lines in one map. A leak under the waste makes the rock conductive, so on a section the waste seems to go deeper there. This page
measures the depth of the limit of 100 ohm.m along the 2000 and 3000 lines, and looks for places where it goes down.

Depth of the limit
------------------

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> sections = pd.read_csv("sections.csv")
   >>> def base(line, x):
   ...     """Depth where 100 ohm.m is passed under one place (m)."""
   ...     here = sections[
   ...         (sections["line"] == line)
   ...         & sections["x"].between(x - 5, x + 5)
   ...         & sections["depth"].between(7, 46)
   ...     ]
   ...     log = np.log(here["resistivity"]).groupby(here["depth"]).mean()
   ...     if log.iloc[0] > np.log(100):
   ...         return 0.0
   ...     rock = np.flatnonzero(log > np.log(100))
   ...     if len(rock) == 0:
   ...         return 46.0
   ...     two = slice(rock[0] - 1, rock[0] + 1)
   ...     return np.interp(np.log(100), log.iloc[two], log.index[two])
   >>> lines = [f"G20{n}0" for n in range(7)]
   >>> lines += [f"G30{n}0" for n in range(5)]
   >>> table = pd.DataFrame(
   ...     {x: [base(line, x) for line in lines] for x in range(70, 231, 10)},
   ...     index=lines,
   ... )
   >>> print(table.round(0).astype(int).to_string())
          70   80   90   100  110  120  130  140  150  160  170  180  190  200  210  220  230
   G2000   15   17   21   24   26   28   29   25   21   46   46   46   46   33   23   31   35
   G2010   11   19   24   25   23   22   22   18   11   46   46   46   46   20   21   23   26
   G2020   13   19   25   27   27   27   26   23   17   32   46   46   46   23   19   23   25
   G2030   12   16   20   22   23   23   22   20   17   23   33   38   37   35   30   25   24
   G2040   12   17   20   23   25   25   24   22   21   20   18   26   36   39   36   31   28
   G2050   10   14   15   21   29   32   28   20   14   15   15   28   34   29   21   21   22
   G2060   17   28   30   27   24   27   29   28   21   14   46   46   46   46   27   20   20
   G3000   17   25   33   38    0   35   30   26   21   21   23   25   25   22   18   17   17
   G3010   21   26   29   29   28   26   23   20   21   24   26   27   26   23   19   18   18
   G3020   26   27   25   23   22   20   19   18   16   19   22   21   19   17   16   16   16
   G3030   25   27   27   26   25   23   21   20   22   28   31   31   28   25   23   24   24
   G3040   27   29   29   27   25   24   24   24   25   30   33   31   25   23   22   24   27

46 means that the section never passes 100 ohm.m: it is conductive down to its end. The 0 of G3000 at 110 m is a small resistive
place at 9 m, just above the limit, and not the rock.

.. figure:: /images/tutorials/chaling/base_map.png
   :alt: Two maps of the depth of the waste, with the zones of the report.
   :align: center
   :width: 100%

   The depth of the limit under each line. Dark blue is deep. The black circles are the places where the section never passes 100 ohm.m.

A trough on the 2000 lines
--------------------------

On G2000, G2010 and G2020, the limit falls from 11 to 21 m at station 150 to more than 46 m between 170 and 190 m, then rises again. The low place continues on
the next lines, a little farther along: near 180 to 200 m on G2030 to G2050. Seven lines, each calculated alone, show one body that is at least 30 m
long. **Zone 2** of the report covers only its north-eastern edge.

G2060 is noisier, and its deep part should not be used alone.

A soft hollow on the 3000 lines
-------------------------------

The 3000 lines show no opening like this. The limit goes down to 38 m on G3000 between 100 and 120 m, and to 29 m on G3010 near 100 m. This is **15 to 45 m beside zone 1** of the report, which is at 135 to 145 m on G3000 and at 125 to 135 m on G3010. Under zone 1 itself, WATex finds rock at 21 to 28 m.

Two explanations
----------------

A low place of the limit is not always a leak:

- **the waste is really thicker there**, for example in an old valley under the landfill;
- **the leachate is in the rock**, because the membrane is broken.

Both look the same on a resistivity section. The long and narrow form of the trough, across seven lines, fits an old valley as well as a leak. The plans of the
bottom of the landfill can answer this in one hour. **Ask for them before any digging.**

But first, is the trough really that deep? A section always shows something at 40 m, even when the measurements say
nothing there.

Next: :doc:`certainty`.
