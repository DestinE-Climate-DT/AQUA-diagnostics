"""Module for plotting multiple vertical profiles in a grid layout."""

from typing import Union

import matplotlib.pyplot as plt
import xarray as xr
from mpl_toolkits.axes_grid1 import make_axes_locatable

from aqua.core.graphics import plot_vertical_profile
from aqua.core.graphics.styles import ConfigStyle
from aqua.core.logger import log_configure
from aqua.core.util import evaluate_colorbar_limits, grid_figure_size, plot_box
from aqua.diagnostics.base.defaults import DEFAULT_OCEAN_VERT_COORD


def plot_multivars_vertical_profile(
    maps: list[xr.DataArray],
    sym: bool = False,
    style=None,
    figsize: tuple = None,
    ncols: int = None,
    nrows: int = None,
    vert_coord: str = DEFAULT_OCEAN_VERT_COORD,
    vmin: float = None,
    vmax: float = None,
    nlevels: int = 12,
    title: str = None,
    titles: list = None,
    cmap: Union[str, list] = "RdBu_r",
    cbar_labels: list = None,
    return_fig: bool = False,
    ytext: list = None,
    loglevel: str = "WARNING",
    **kwargs,
):
    """Plot multiple vertical profiles in a grid layout.

    This is supposed to be used for vertical profiles to be compared together.
    A list of xarray.DataArray objects is expected and a profile is plotted for each of them.

    Args:
        maps (list):          list of xarray.DataArray objects
        sym (bool,opt):       symmetric colorbar, default is False
        style (str,opt):      style for the plot, default is the AQUA style
        figsize (tuple,opt):  figure size. Here the full figure size is set.
        nrows (int,opt):      number of rows in the subplot grid, default is None (auto)
        ncols (int,opt):      number of columns in the subplot grid, default is None (auto)
        vert_coord (str,opt): name of the vertical dimension coordinate, default is DEFAULT_OCEAN_VERT_COORD
        vmin (float,opt):     minimum value for the colorbar, default is None
        vmax (float,opt):     maximum value for the colorbar, default is None
        nlevels (int,opt):    number of levels for the colorbar, default is 12
        title (str,opt):      super title for the figure
        titles (list,opt):    list of titles for the subplots
        cmap (str or list,opt): colormap, or one per column, default is 'RdBu_r'
        cbar_labels (list,opt): colorbar labels
        return_fig (bool,opt): return the figure, default is False
        ytext (list,opt):     list of y-axis text labels for each subplot, default is None
        loglevel (str,opt):   log level, default is 'WARNING'
        **kwargs:             Keyword arguments for plot_vertical_profile

    Raises:
        ValueError: if nothing to plot, i.e. maps is None or not a list of xarray.DataArray

    Returns:
        fig: the matplotlib Figure object if return_fig=True, otherwise None.

    """
    logger = log_configure(loglevel, "plot_maps")
    ConfigStyle(style=style, loglevel=loglevel)

    if maps is None or any(not isinstance(data_map, xr.DataArray) for data_map in maps):
        raise ValueError("Maps should be a list of xarray.DataArray")
    else:
        logger.debug("Loading maps")
        maps = [data_map.load(keep_attrs=True) for data_map in maps]

    # Generate the figure, if the number of rows and columns is not provided,
    # try to make a square figure with a reasonable aspect ratio
    if not nrows and not ncols:
        nrows, ncols = plot_box(len(maps))
    figsize = figsize if figsize is not None else grid_figure_size(nrows, ncols, panel_ratio=1)
    logger.debug("Creating a %d x %d grid with figsize %s", nrows, ncols, figsize)

    fig = plt.figure(figsize=figsize)

    # Adjust the location of the subplots on the page to make room for the colorbar
    # (wspace: room for each colorbar label next to the depth axis of the following panel)
    fig.subplots_adjust(bottom=0.25, top=0.9, left=0.08, right=0.9, wspace=0.7, hspace=0.8)

    for i in range(len(maps)):
        vmin, vmax = evaluate_colorbar_limits(maps=maps[i], sym=sym)

        logger.debug("Plotting map %d", i)
        fig, ax = plot_vertical_profile(
            data=maps[i],
            lev_name=vert_coord,
            vmin=vmin,
            vmax=vmax,
            nlevels=nlevels,
            title=titles[i] if titles is not None else None,
            grid=False,
            add_land=True,
            cbar=False,
            return_fig=True,
            fig=fig,
            loglevel=loglevel,
            ax_pos=(nrows, ncols, i + 1),
            **kwargs,
        )
        depth_units = maps[i][vert_coord].attrs.get("units", "m") or "m"
        ax.set_ylabel(f"{vert_coord} [{depth_units}]")
        if ytext:
            logger.debug("Adding text in the plot: %s", ytext[i])
            ax.text(-0.3, 0.33, ytext[i], fontsize="large", color="dimgray", rotation=90, transform=ax.transAxes, ha="center")

        # Retrieve last plotted object for colorbar (QuadMesh or ContourSet)
        if ax.collections:
            mappable = ax.collections[-1]
        elif ax.images:
            mappable = ax.images[-1]
        else:
            logger.warning("No mappable object found for subplot %d", i)
            continue

        # Update mappable normalization and cmap
        mappable.set_norm(plt.Normalize(vmin=vmin, vmax=vmax))
        mappable.set_cmap(cmap[i % ncols] if isinstance(cmap, (list, tuple)) else cmap)

        # Attach colorbar
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.15, axes_class=plt.Axes)
        cbar = fig.colorbar(mappable, cax=cax, orientation="vertical")
        # Units sit under the bar, below the latitude label. A side label is rotated
        # and runs into the next panel; an xlabel on the bar lands on that latitude label.
        if cbar_labels and i < len(cbar_labels) and cbar_labels[i]:
            cbar.ax.text(
                0.5,
                -0.14,
                cbar_labels[i],
                transform=cbar.ax.transAxes,
                ha="center",
                va="top",
                clip_on=False,
            )

    # Add a super title
    if title:
        logger.debug("Setting super title to %s", title)
        fig.suptitle(title, y=1.1)

    if return_fig:
        return fig
