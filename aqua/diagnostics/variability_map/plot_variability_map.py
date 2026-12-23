import xarray as xr

from aqua.core.graphics import plot_single_map, plot_single_map_diff
from aqua.core.util import get_projection
from aqua.diagnostics.base import PlotBase


class PlotVariabilityMap(PlotBase):
    """
    Plot variability (STD) maps and the difference of variability maps between data and reference.

    The dataset, realization, region and period of the titles and filenames are read from the ``AQUA_*``
    attributes of the maps, as computed by ``VariabilityMap``.

    Note: Variability means STD in this diagnostic
    """

    def __init__(self, diagnostic_name: str = "variability_map", **kwargs):
        """
        Initialize the PlotVariabilityMap.

        Args:
            diagnostic_name (str, optional): Name used for the output files, usually the collection name.
                Default is 'variability_map'.
            **kwargs: outputdir, overwrite, save_format, dpi and loglevel, see :class:`aqua.diagnostics.base.PlotBase`.
        """
        super().__init__(diagnostic_name=diagnostic_name, **kwargs)

    def plot(
        self,
        dataset_std: xr.DataArray,
        vmin: float = None,
        vmax: float = None,
        cmap: str = "RdBu_r",
        contour: bool = False,
        gridlines: bool = False,
        proj: str = "robinson",
        proj_params: dict = None,
        figsize: tuple = None,
    ):
        """
        Plot and save a variability map.

        Args:
            dataset_std (xarray.DataArray): The STD map, global or of a region.
            vmin (float, optional): Minimum value of the colorbar. If None, the minimum of the map.
            vmax (float, optional): Maximum value of the colorbar. If None, the maximum of the map.
            cmap (str, optional): Colormap. Default is 'RdBu_r'.
            contour (bool, optional): Whether to plot using filled contours. Default is False.
            gridlines (bool, optional): Whether to draw gridlines. Default is False.
            proj (str, optional): Map projection type. Default is 'robinson'.
            proj_params (dict, optional): Additional keyword arguments passed to the projection.
            figsize (tuple, optional): Size of the figure. Default is None, for the common size of the AQUA maps.

        Returns:
            tuple: The matplotlib Figure (already closed) and Axes.
        """
        self.get_data_info(dataset_std)
        long_name = self._variable(dataset_std)
        self.logger.info("Plotting variability (STD) map of %s for %s %s", long_name, self.models[0], self.exps[0])

        vmin = float(dataset_std.min()) if vmin is None else vmin
        vmax = float(dataset_std.max()) if vmax is None else vmax
        if vmin == vmax:
            # Constant field: let plot_single_map choose the limits
            self.logger.info("STD is the same everywhere")
            vmin = vmax = None

        fig, ax = plot_single_map(
            data=dataset_std,
            contour=contour,
            return_fig=True,
            title=self.set_title(
                diagnostic="Variability Map", variable=long_name, startyear=self.startdates[0], endyear=self.enddates[0]
            ),
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            proj=get_projection(proj, **(proj_params or {})),
            add_land=True,
            cyclic_lon=self._cyclic_lon(dataset_std),
            gridlines=gridlines,
            figsize=figsize,
            loglevel=self.loglevel,
        )
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

        description = (
            f"Variability map of {long_name} for {self.models[0]} {self.exps[0]} ({self.startdates[0]} to {self.enddates[0]})"
        )
        self._save(fig, dataset_std, "variability_map", description)
        return fig, ax

    def plot_diff(
        self,
        dataset_std: xr.DataArray,
        dataset_std_ref: xr.DataArray,
        vmin_diff: float = None,
        vmax_diff: float = None,
        cmap: str = "RdBu_r",
        contour: bool = False,
        gridlines: bool = False,
        proj: str = "robinson",
        proj_params: dict = None,
        figsize: tuple = None,
    ):
        """
        Plot and save the difference in variability between a model and a reference, where the reference has data.

        Args:
            dataset_std (xarray.DataArray): The STD map of the model, global or of a region.
            dataset_std_ref (xarray.DataArray): The STD map of the reference, on the same grid.
            vmin_diff (float, optional): Minimum value of the colorbar, used only together with vmax_diff.
            vmax_diff (float, optional): Maximum value of the colorbar. Without both limits, they are symmetric around zero.
            cmap (str, optional): Colormap. Default is 'RdBu_r'.
            contour (bool, optional): Whether to plot using filled contours. Default is False.
            gridlines (bool, optional): Whether to draw gridlines. Default is False.
            proj (str, optional): Map projection type. Default is 'robinson'.
            proj_params (dict, optional): Additional keyword arguments passed to the projection.
            figsize (tuple, optional): Size of the figure. Default is None, for the common size of the AQUA maps.

        Returns:
            tuple: The matplotlib Figure (already closed) and Axes.

        Raises:
            ValueError: If the two maps are not on the same grid.
        """
        self.get_data_info(dataset_std, dataset_std_ref)
        long_name = self._variable(dataset_std)

        # Different grids would silently be reduced to their common points
        dataset_std, dataset_std_ref = xr.align(dataset_std, dataset_std_ref, join="exact")
        # Compare only where the reference has data (e.g. AVISO has none under the sea ice)
        dataset_std = dataset_std.where(dataset_std_ref.notnull())

        fig, ax = plot_single_map_diff(
            data=dataset_std,
            data_ref=dataset_std_ref,
            contour=contour,
            return_fig=True,
            title=self.set_title(
                diagnostic="Variability",
                variable=long_name,
                startyear=self.startdates[0],
                endyear=self.enddates[0],
                comparison="\nminus",
                ref_startyear=self.ref_startdates[0],
                ref_endyear=self.ref_enddates[0],
            ),
            sym=vmin_diff is None or vmax_diff is None,
            vmin_fill=vmin_diff,
            vmax_fill=vmax_diff,
            cmap=cmap,
            add_land=True,
            cyclic_lon=self._cyclic_lon(dataset_std),
            proj=get_projection(proj, **(proj_params or {})),
            figsize=figsize,
            gridlines=gridlines,
            loglevel=self.loglevel,
        )
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

        description = (
            f"Difference between the variability of {long_name} for {self.models[0]} {self.exps[0]} "
            f"({self.startdates[0]} to {self.enddates[0]}) and the reference {self.ref_models[0]} {self.ref_exps[0]} "
            f"({self.ref_startdates[0]} to {self.ref_enddates[0]})"
        )
        self._save(fig, dataset_std, "variability_map_difference", description)
        return fig, ax

    @staticmethod
    def _variable(data):
        """Name of the variable in titles and descriptions, with its preprocessing (e.g. 'detrended anomalies')."""
        long_name = data.attrs.get("long_name", data.name)
        preprocessing = data.attrs.get("AQUA_preprocessing")
        return f"{long_name} {preprocessing.replace('_', ' ')}" if preprocessing else long_name

    def _cyclic_lon(self, data):
        """Whether the map goes around the globe: closing a regional one would add a wrong column at its eastern edge."""
        return self.region is None or float(data.lon.max() - data.lon.min()) >= 350

    def _save(self, fig, data, diagnostic_product, description):
        """Save a figure, with a region key even in the global case to have a stable filename."""
        if self.region is not None:
            description += f" for {self.region}"
        region = self.region.replace(" ", "").lower() if self.region is not None else "global"
        extra_keys = {"var": data.name, "region": region}
        # The STD of the anomalies or of the detrended data must not overwrite the one of the data
        if "AQUA_preprocessing" in data.attrs:
            extra_keys["preprocessing"] = data.attrs["AQUA_preprocessing"]
        self.save_plot(fig, diagnostic_product, extra_keys=extra_keys, description=description)
