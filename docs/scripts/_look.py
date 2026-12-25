"""Give the look of WATex to the figures of the documentation."""

from matplotlib.projections.polar import PolarAxes

import watex as wx
from watex.api._look import FONT
from watex.plotting._arrows import set_arrows


def dress(figure):
    """Finish the axes that a script drew with Matplotlib alone.

    The figures of WATex already have the look.
    """
    for ax in figure.axes:
        ready = ax.xaxis.label.get_fontfamily()[0] == FONT
        bar = hasattr(ax, "_colorbar")
        other = isinstance(ax, PolarAxes) or hasattr(ax, "zaxis")
        if ax.axison and not (ready or bar or other):
            wx.apply_look(ax)
            if ax.images:
                set_arrows(ax, False)  # a table of colors
    texts = list(figure.texts)
    for legend in figure.legends:
        texts += [legend.get_title(), *legend.get_texts()]
    for text in texts:
        text.set_fontfamily([FONT, "DejaVu Sans"])
