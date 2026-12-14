"""Module to plot multiple timeseries data.

This function is custom for the Ocean Drift diagnostics in AQUA.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from aqua.core.graphics import ConfigStyle, plot_timeseries
from aqua.core.logger import log_configure
from aqua.core.timstat import TimStat
from aqua.core.util import grid_figure_size
from aqua.diagnostics.base.defaults import DEFAULT_OCEAN_VERT_COORD

from .util import add_row_label, set_year_ticks


def plot_multi_timeseries(
    maps: list,
    levels: list = None,
    line_plot_colours: dict = None,
    figsize: tuple = None,
    variables: list = None,
    vert_coord: str = DEFAULT_OCEAN_VERT_COORD,
    fig: plt.Figure = None,
    ax: plt.Axes = None,
    style=None,
    text: list[float] = None,
    title: str = None,
    titles: list[str] = None,
    ylabels: list[str] = None,
    return_fig=True,
    loglevel="WARNING",
    **kwargs,
):
    """Plot multiple time series (e.g., at different levels or for different variables) in a grid layout.

    Args:
        maps (list): List of xarray datasets containing the data to be plotted.
        levels (list, optional): List of levels to plot for each variable (used for labeling and selection).
        line_plot_colours (dict, optional): Colors of the lines of each variable, as {variable: list of colors}.
        figsize (tuple, optional): Size of the figure (width, height). If None, it is set automatically.
        variables (list, optional): List of variable names to plot from each dataset.
        vert_coord (str, optional): Name of the vertical dimension coordinate. Default is DEFAULT_OCEAN_VERT_COORD.
        fig (plt.Figure, optional): Matplotlib Figure to plot on. If None, a new figure is created.
        ax (plt.Axes, optional): Matplotlib Axes to plot on. If None, new axes are created.
        style (str, optional): Plot style to use (default is AQUA style).
        text (list, optional): List of text annotations for each subplot.
        title (str, optional): Title for the entire figure.
        titles (list of str, optional): List of titles for each subplot. If None, no titles will be set.
        ylabels (list of str, optional): List of y-axis labels for each subplot, replacing the default
            ones built from the data attributes. A None entry leaves the y-axis of that subplot unlabelled.
        return_fig (bool, optional): If True, return the matplotlib Figure object.
        loglevel (str, optional): Logging level for the function.
        **kwargs: Additional keyword arguments passed to the plotting function.

    Returns:
        matplotlib.figure.Figure or None: The matplotlib Figure object if return_fig is True, otherwise None.

    """
    logger = log_configure(loglevel, "plot_multi_hovmoller")
    ConfigStyle(style=style, loglevel=loglevel)

    if all(isinstance(data_map, xr.Dataset) for data_map in maps):
        nrows = len(maps)
        ncols = len(variables)
        figsize = figsize if figsize is not None else grid_figure_size(nrows, ncols, panel_ratio=0.9)
        logger.debug("Creating a %d x %d grid with figsize %s", nrows, ncols, figsize)

    # Yearly means once the record is longer than 5 years, so the lines stay readable. Incomplete years
    # are dropped, since their seasonal bias would look like a drift, and each mean is placed mid-year.
    start = pd.Timestamp(maps[0].time.values[0])
    end = pd.Timestamp(maps[0].time.values[-1])
    if end - start > pd.Timedelta(days=5 * 365):
        logger.info("Series is longer than 5 years, plotting yearly means")
        timstat = TimStat(loglevel=loglevel)
        maps = [timstat.timstat(data, stat="mean", freq="YS", exclude_incomplete=True, center_time=True) for data in maps]

    fig = plt.figure(figsize=figsize)
    spec = fig.add_gridspec(nrows=nrows, ncols=ncols, wspace=0.28, hspace=0.55)

    data_labels = [str(x) for x in levels]

    for j in range(nrows):
        for i, var in enumerate(variables):
            k = j * len(variables) + i
            ax = fig.add_subplot(spec[j, i])
            logger.debug("Creating subplot for variable %s at (%d, %d)", var, j, i)

            fig, ax = plot_timeseries(
                [maps[j][var].sel({vert_coord: level}) for level in maps[j][var][vert_coord]],
                data_labels=data_labels,
                legend=False,
                title=titles[k] if titles else None,
                ax=ax,
                fig=fig,
                loglevel=loglevel,
                colors=line_plot_colours.get(var) if line_plot_colours else None,
            )
            # The line colours change with the variable, so each panel has its own legend below it
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.28),
                ncol=4,
                frameon=False,
                borderaxespad=0,
                handlelength=1.2,
                columnspacing=1.0,
            )
            drift_type = maps[j].attrs.get("AQUA_ocean_drift_type", "full")
            if drift_type != "full":
                limit = np.nanmax(np.abs(maps[j][var].values))
                ax.set_ylim(-limit, limit)
            if ylabels is not None:
                ax.set_ylabel(ylabels[k] or "")
            set_year_ticks(ax)

            if text and text[k]:
                add_row_label(ax, text[k])

    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.08, top=0.92)

    if title:
        logger.debug("Setting super title to %s", title)
        fig.suptitle(title)

    if return_fig:
        return fig
