"""Module for plotting multiple 2D trend maps in a grid layout."""

from typing import Union

import cartopy.crs as ccrs
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib import ticker

from aqua.core.graphics import ConfigStyle
from aqua.core.graphics.single_map import plot_single_map
from aqua.core.logger import log_configure
from aqua.core.util import add_cyclic_lon, evaluate_colorbar_limits, generate_colorbar_ticks, grid_figure_size


def _style_axes(ax, is_polar: bool, row: int, col: int, nrows: int, ncols: int):
    """Apply projection-specific styling (aspect, boundary, gridlines) to a subplot axis."""
    if is_polar:
        theta = np.linspace(0, 2 * np.pi, 100)
        verts = np.vstack([np.sin(theta), np.cos(theta)]).T
        circle = mpath.Path(verts * 0.5 + 0.5)
        ax.set_boundary(circle, transform=ax.transAxes)
        ax.set_facecolor(color="grey")  # no data, e.g. below the sea floor: white is a zero trend
        return

    ax.set_aspect("auto")  # stretch plot to fill subplot
    ax.set_facecolor(color="grey")  # adding land
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.3)
    gl.xlabel_style = {"color": "gray"}
    gl.ylabel_style = {"color": "gray"}
    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = row == nrows - 1
    gl.left_labels = col != ncols - 1


def plot_maps(
    maps: list[xr.DataArray],
    style=None,
    title: str = None,
    titles: list = None,
    proj: ccrs.Projection = ccrs.PlateCarree(),
    extent: list = None,
    col_vmin: list = None,
    col_vmax: list = None,
    sym: bool = True,
    cmap: Union[str, list] = "RdBu_r",
    cbar_labels: list = None,
    ytext: list = None,
    nrows: int = 6,
    ncols: int = 2,
    transform_first: bool = False,
    cyclic_lon: bool = True,
    loglevel: str = "WARNING",
    return_fig: bool = True,
    nlevels: int = 12,
    **kwargs,
):
    """Plot multiple 2D maps (xarray DataArrays) in a grid layout.

    Parameters
    ----------
    maps : list[xr.DataArray]
        List of xarray DataArrays to plot.
    style : str, optional
        Plot style preset or name. If None, uses the default AQUA style.
    title : str, optional
        Overall figure title.
    titles : list[str], optional
        List of subplot titles corresponding to each DataArray in `maps`.
    proj : cartopy.crs.Projection, optional
        Map projection for plotting (default: PlateCarree).
    extent : list[float], optional
        Geographic extent as [lon_min, lon_max, lat_min, lat_max].
    cmap : str or list, optional
        Colormap name, or one name per column (default: "RdBu_r").
    cbar_labels : list[str], optional
        List of colorbar labels for each subplot.
    sym : bool, optional
        If True, use symmetric colorbar limits around zero (default: False).
    col_vmin : list[float], optional
        Per-column minimum colorbar values. Overrides automatic limits when provided (None: automatic for that column).
    col_vmax : list[float], optional
        Per-column maximum colorbar values. Overrides automatic limits when provided (None: automatic for that column).
    ytext : list[str], optional
        Text annotations to place on the y-axis of each subplot.
    nrows : int, optional
        Number of rows in the subplot grid (default: 6).
    ncols : int, optional
        Number of columns in the subplot grid (default: 2).
    transform_first : bool, optional
        If True, apply coordinate transformation before plotting.
    cyclic_lon : bool, optional
        Whether to make longitude cyclic for continuous global maps.
    loglevel : str, optional
        Logging verbosity level (default: "WARNING").
    return_fig : bool, optional
        If True, return the Matplotlib figure object (default: True).
    nlevels : int, optional
        Number of discrete color levels in the colormap (default: 12).
    **kwargs
        Additional keyword arguments passed to the underlying contour or pcolormesh function.

    Returns
    -------
    matplotlib.figure.Figure or None
        The Matplotlib figure if `return_fig=True`, otherwise None.

    Notes
    -----
    This function provides a convenient way to visualize multiple geospatial fields
    using Cartopy. Handles projection setup, cyclic longitude wrapping, and optional
    labeling automatically.

    """
    logger = log_configure(loglevel, "plot_maps")
    ConfigStyle(style=style, loglevel=loglevel)

    if maps is None or any(not isinstance(data_map, xr.DataArray) for data_map in maps):
        raise ValueError("Maps should be a list of xarray.DataArray")
    logger.debug("Loading maps")
    maps = [data_map.load(keep_attrs=True) for data_map in maps]

    is_polar = isinstance(proj, ccrs.Orthographic)
    figsize = grid_figure_size(nrows, ncols, panel_ratio=1.0 if is_polar else 0.55)
    fig = plt.figure(figsize=figsize)
    fig.subplots_adjust(left=0.15, right=0.97, hspace=0.15 if is_polar else 0.08, wspace=0.05)

    for i in range(len(maps)):
        try:
            maps[i] = add_cyclic_lon(maps[i])
        except Exception as e:
            logger.warning(f"Could not add cyclic longitude to map {i}: {e}")

        row = i // ncols
        col = i % ncols
        this_cmap = cmap[col] if isinstance(cmap, (list, tuple)) else cmap

        if col_vmin and col_vmax and col_vmin[col] is not None and col_vmax[col] is not None:
            vmin, vmax = col_vmin[col], col_vmax[col]
            if sym:
                vmin, vmax = -max(abs(vmin), abs(vmax)), max(abs(vmin), abs(vmax))
        else:
            col_maps = [maps[j] for j in range(len(maps)) if j % ncols == col]
            vmin, vmax = evaluate_colorbar_limits(maps=col_maps, sym=sym)

        ticks = np.linspace(vmin, vmax, int(nlevels / 2) + 1)
        if len(ticks) < 3:  # ensure at least 3 ticks for colorbar
            ticks = np.linspace(vmin, vmax, 3)
        logger.debug(f"Colorbar limits for map {i}: vmin={vmin}, vmax={vmax}")

        logger.debug("Plotting map %d", i)
        fig, ax = plot_single_map(
            data=maps[i],
            contour=True,
            proj=proj,
            extent=extent,
            vmin=vmin,
            vmax=vmax,
            nlevels=nlevels,
            title=titles[i] if titles is not None else None,
            cmap=this_cmap,
            cbar=False,
            transform_first=transform_first,
            add_land=is_polar,
            return_fig=True,
            cyclic_lon=cyclic_lon,
            fig=fig,
            gridlines=is_polar,
            loglevel=loglevel,
            ax_pos=(nrows, ncols, i + 1),
            ticks_rounding=0,
            coastlines=is_polar,
            **kwargs,
        )
        _style_axes(ax, is_polar=is_polar, row=row, col=col, nrows=nrows, ncols=ncols)

        if ytext:
            ax.text(
                -0.20,
                0.5,
                ytext[i],
                fontsize="large",
                color="dimgray",
                rotation=90,
                transform=ax.transAxes,
                ha="center",
                va="center",
            )
        if row == nrows - 1:
            if ax.collections:
                mappable = ax.collections[0]  # the trend is drawn first, then coastlines and land on polar maps
            elif ax.images:
                mappable = ax.images[-1]
            else:
                logger.warning("No mappable object found for subplot %d", i)
                continue

            # Update mappable normalization and cmap
            mappable.set_norm(plt.Normalize(vmin=vmin, vmax=vmax))
            mappable.set_cmap(this_cmap)

            pos = ax.get_position()
            cax = fig.add_axes([pos.x0, pos.y0 - 0.05, pos.width, 0.02])
            cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
            cbar.set_label(cbar_labels[i])

            cbar_ticks = generate_colorbar_ticks(
                vmin=vmin,
                vmax=vmax,
                sym=sym,
                nlevels=4,
                ticks_rounding=4,
                loglevel=loglevel,
            )
            cbar.set_ticks(cbar_ticks)
            formatter = ticker.ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((0, 0))  # always scientific notation
            cbar.ax.xaxis.set_major_formatter(formatter)
        if titles and titles[i]:
            ax.set_title(titles[i])

    if title:
        plt.suptitle(title, y=0.95)

    if return_fig:
        return fig
