"""Figure text style for the manuscript: every text in Times New Roman at 14 pt.

to14(fig) is called just before a figure is saved. It sets every visible text to 14 pt Times New Roman (Liberation
Serif, its metric-compatible clone, if Times New Roman is not installed) and enlarges the canvas by k = 14 / (smallest
font size used) so that no text needs more room than it had; line widths, marker and arrow sizes are scaled by the
same k, so the figure looks the same, only larger. In the paper the figures are scaled to the column or page width.
"""
import matplotlib
from matplotlib import font_manager
from matplotlib.collections import Collection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.text import Annotation, Text
from matplotlib.ticker import AutoLocator, MaxNLocator

SIZE = 14
_names = {f.name for f in font_manager.fontManager.ttflist}
FAMILY = [n for n in ("Times New Roman", "Liberation Serif") if n in _names][:1] + ["STIXGeneral"]  # STIX (Times-like) for missing glyphs
matplotlib.rcParams.update({"font.family": "serif", "font.serif": FAMILY + list(matplotlib.rcParams["font.serif"]),
                            "mathtext.fontset": "stix"})


def to14(fig):
    matplotlib.rcParams.update({"mathtext.fontset": "stix", "font.family": "serif", "font.serif": FAMILY})
    fig.canvas.draw()  # creates the tick labels, which otherwise appear only while saving
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    if not texts:
        return fig
    k = SIZE / min(t.get_fontsize() for t in texts)
    for t in fig.findobj(Text):  # every text, also tick labels that are still empty
        t.set_fontfamily(FAMILY)
        t.set_math_fontfamily("stix")
    w, h = fig.get_size_inches()
    fig.set_size_inches(w * k, h * k)
    for t in texts:
        t.set_fontsize(SIZE)
        t.set_fontfamily(FAMILY)
        t.set_math_fontfamily("stix")  # Times-like maths, also for texts created before this call
    for ax in fig.axes:  # larger tick labels need fewer ticks
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_locator()) is AutoLocator:
                axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    for t in fig.findobj(Annotation):  # offsets in points grow with the canvas
        if t.anncoords == "offset points":
            x, y = t.xyann
            t.xyann = (x * k, y * k)
    seen = set()
    for o in fig.findobj():
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, Line2D):
            o.set_linewidth(o.get_linewidth() * k)
            o.set_markersize(o.get_markersize() * k)
            o.set_markeredgewidth(o.get_markeredgewidth() * k)
        elif isinstance(o, FancyArrowPatch):
            o.set_linewidth(o.get_linewidth() * k)
            o.set_mutation_scale(o.get_mutation_scale() * k)
        elif isinstance(o, Patch):
            o.set_linewidth(o.get_linewidth() * k)
        elif isinstance(o, Collection):
            o.set_linewidths([lw * k for lw in o.get_linewidths()])
    return fig
