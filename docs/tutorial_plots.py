"""
Matplotlib backend used only by `just tutorial-plots`.

Save each example's normal PNG and render its plot again on a dark canvas.
The two versions share the data, fits, scales and axis limits.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import Collection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_hex, to_rgba
from matplotlib.contour import ContourSet
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

BACKGROUND = '#171b20'
# Group the examples' print colors by their role in the dark palette.
_PALETTE = {
    '#e4edf5': '#000000 #182b3a #172944 #192f48 #172d4c #172f44 #192f44 #19324b #21384e #273654 #2a3641',
    '#b9ccdc': '#40566c #415971 #425771 #405978 #3a5c79 #526b7b',
    '#93aec0': '#517b86 #597384 #50738c #58758e #63798a #556578 #677d90 #678193 #718497 #77929c #74869b #7a8e9c',
    '#738999': '#8b9caa #99abb6 #a2aeba #8094a3 #8597aa',
    '#34404c': '#e0e9ef #dbe4ea #d1dce4 #cfdce4',
    '#283747': '#e6eef4 #e5edf4 #f1f5fa',
    '#34506a': '#c7d9ed',
    '#183834': '#e8f5f2',
    '#204e4c': '#b6e6dc #a5dfd7 #b8e5dc',
    '#328c83': '#72c8bb',
    '#5cddc6': '#007c73 #006c72 #00796c #00796e #087873 #007566 #00685e',
    '#ffa36a': '#bd521c #b64c15 #b24b16 #c1541a #c0541d #c05e22 #c35620 #cd5416 #d06325',
    '#66402d': '#f6d4b5',
    '#8dbbff': '#375788 #3571b7 #47619b #49668a #58699e',
    '#d7a3f5': '#77519a #7056a2 #7a417c',
    '#2d8c86': '#50afa0',
    '#205d5b': '#9ad6cc',
    '#183f40': '#c8e9e5',
    '#192c31': '#eaf6f4',
    '#95eee1': '#19716f',
}
_DARK = {old: new for new, colors in _PALETTE.items() for old in colors.split()}
# Soften solid fills while keeping thin lines bright.
_FILLS = {**_DARK, '#ffffff': BACKGROUND, '#007566': '#1f9a8e'}

# Keep deficits blue and excesses red. A white midpoint would make an
# otherwise featureless map of residuals the brightest part of the page.
_DIVERGING = LinearSegmentedColormap.from_list(
    'dark_RdBu_r',
    ['#a3e1ff', '#58b1ed', '#397eb7', '#294e73', '#252b34', '#69404a', '#b14e51', '#f27a61', '#ffd2ae'],
)


def _color(value, *, fill=False):
    rgba = to_rgba(value)
    if not rgba[3]:
        return 'none'
    palette = _FILLS if fill else _DARK
    return to_rgba(palette.get(to_hex(rgba), rgba), rgba[3])


def _dark_theme(figure) -> None:
    for artist in figure.findobj():
        if isinstance(artist, Text):
            artist.set_color(_color(artist.get_color()))
        elif isinstance(artist, Line2D):
            artist.set_markerfacecolor(_color(artist.get_markerfacecolor(), fill=True))
            artist.set_markeredgecolor(_color(artist.get_markeredgecolor()))
            artist.set_color(_color(artist.get_color()))
        elif isinstance(artist, Patch):
            artist.set_facecolor(_color(artist.get_facecolor(), fill=True))
            artist.set_edgecolor(_color(artist.get_edgecolor()))
        elif isinstance(artist, Collection) and artist.get_cmap().name == 'RdBu_r':
            artist.set_cmap(_DIVERGING)
        elif isinstance(artist, ContourSet) and isinstance(artist.cmap, ListedColormap):
            artist.set_cmap(ListedColormap([_color(c, fill=artist.filled) for c in artist.cmap.colors]))
        elif isinstance(artist, Collection) and artist.get_array() is None:
            if len(faces := artist.get_facecolors()):
                artist.set_facecolors([_color(c, fill=True) for c in faces])
            if len(edges := artist.get_edgecolors()):
                artist.set_edgecolors([_color(c) for c in edges])


class FigureCanvas(FigureCanvasAgg):
    """Render a second PNG alongside each saved figure without refitting."""

    def print_figure(self, filename, dpi=None, facecolor=None, *args, **kwargs):
        super().print_figure(filename, dpi, facecolor, *args, **kwargs)
        if isinstance(filename, (str, Path)) and Path(filename).suffix == '.png':
            path = Path(filename)
            dark = deepcopy(self.figure)
            _dark_theme(dark)
            FigureCanvasAgg(dark).print_figure(path.with_stem(path.stem + '-dark'), dpi, BACKGROUND, *args, **kwargs)
