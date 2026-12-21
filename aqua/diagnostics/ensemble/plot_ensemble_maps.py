import xarray as xr

from aqua.core.graphics import plot_maps, plot_single_map, plot_single_map_diff
from aqua.core.util import get_projection, unit_to_latex
from aqua.diagnostics.base import SAVE_FORMAT, TitleBuilder
from aqua.diagnostics.biases.stat_bias import StatBias

from .base import BaseMixin

SEASONS = ["DJF", "MAM", "JJA", "SON"]


class PlotEnsembleMaps(BaseMixin):
    """Class to plot the ensmeble 2D Maps lat-lon data"""

    # TODO: support sub-region selection and reggriding option

    def __init__(
        self,
        diagnostic_product: str = "EnsembleMaps",
        catalog_list: list[str] = None,
        model_list: list[str] = None,
        exp_list: list[str] = None,
        source_list: list[str] = None,
        ref_catalog: str = None,
        ref_model: str = None,
        ref_exp: str = None,
        region: str = None,
        diagnostic_name: str = "ensemble",
        var_key: str = "var",
        climatology_product: str = None,
        outputdir="./",
        loglevel: str = "WARNING",
    ):
        """
        Class for plotting ensemble 2D maps latitude-longitude (Lat-Lon) data.

        This class inherits from `BaseMixin` and provides functionality to generate
        plots of ensemble datasets on a latitude-longitude grid. It supports
        multiple catalogs, models, experiments, and sources, and allows saving
        plots as PNG or PDF files. The class is intended for ensemble statistics
        visualization, such as single maps and bias maps.

        Args:
            diagnostic_product (str, optional): Name of the diagnostic product.
                Defaults to "EnsembleMaps".
            catalog_list (list[str], optional): List of catalog names. If None, assigned to 'None_catalog'.
            model_list (list[str], optional): List of model names. If None, assigned to 'None_model'.
            exp_list (list[str], optional): List of experiment names. If None, assigned to 'None_exp'.
            source_list (list[str], optional): List of data source names. If None, assigned to 'None_source'.
            ref_catalog (str, optional): Reference catalog name for bias calculation. Defaults to None.
            ref_model (str, optional): Reference model name for bias calculation. Defaults to None.
            ref_exp (str, optional): Reference experiment name for bias calculation. Defaults to None.
            var_key (str, optional): Metadata key of the variable in the figures (e.g. ``method`` for sea ice).
                Defaults to ``var``.
            climatology_product (str, optional): Product of the maps of the ensemble mean and standard deviation,
                which are climatologies (e.g. ``annual_climatology``). Defaults to None, for ``diagnostic_product``.
            region (str, optional): Name of the region for plotting. Defaults to None.
            diagnostic_name (str, optional): Name of the diagnostic, first part of the output filenames.
                Defaults to "ensemble".
            outputdir (str, optional): Directory to save output plots. Defaults to "./".
            loglevel (str, optional): Logging level. Defaults to "WARNING".

        Attributes:
            diagnostic_product (str): Name of the diagnostic product being visualized.
            catalog_list (list[str]): List of catalogs being processed.
            model_list (list[str]): List of models being processed.
            exp_list (list[str]): List of experiments being processed.
            source_list (list[str]): List of sources being processed.
            ref_catalog (str): Reference catalog for bias calculation.
            ref_model (str): Reference model for bias calculation.
            ref_exp (str): Reference experiment for bias calculation.
            region (str): Region name for plotting.
            outputdir (str): Directory path for saving plots.
            loglevel (str): Logging level for messages.

        Notes:
            - Designed to visualize ensemble data on Lat-Lon grids.
            - Integrates with `BaseMixin` for consistent handling of catalogs, models, and experiments.
            - Uses `self.save_figure` for saving output plots in formats like PNG and PDF.

        TODO:
            - Support sub-region selection for plotting.
            - Add regridding option for datasets with different grids.
            - Include automatic handling of color scales and legends for multiple ensemble members.
            - Enable interactive plotting for enhanced analysis.
        """
        self.diagnostic_product = diagnostic_product
        self.catalog_list = catalog_list
        self.model_list = model_list
        self.exp_list = exp_list
        self.source_list = source_list
        self.ref_catalog = ref_catalog
        self.ref_model = ref_model
        self.ref_exp = ref_exp

        self.region = region
        self.var_key = var_key
        self.climatology_product = climatology_product

        self.outputdir = outputdir
        self.loglevel = loglevel

        super().__init__(
            loglevel=self.loglevel,
            diagnostic_name=diagnostic_name,
            diagnostic_product=self.diagnostic_product,
            catalog_list=self.catalog_list,
            model_list=self.model_list,
            exp_list=self.exp_list,
            source_list=self.source_list,
            ref_catalog=self.ref_catalog,
            ref_model=self.ref_model,
            ref_exp=self.ref_exp,
            region=self.region,
            outputdir=self.outputdir,
        )

    def plot(
        self,
        var: str = None,
        dataset=None,
        long_name=None,
        description=None,
        dpi=300,
        title=None,
        save_format=SAVE_FORMAT,
        vmin=None,
        vmax=None,
        proj="robinson",
        proj_params={},
        transform_first=False,
        cyclic_lon=True,
        contour=True,
        coastlines=True,
        cbar_label=None,
        units=None,
        cmap=None,
        data_name=None,
    ):
        """
        Plot a single 2D latitude-longitude map for the provided dataset.

        Generates a 2D map for a given variable using the specified projection
        and visualization options. The resulting figure can be automatically
        saved as PNG, PDF, or SVG files.

        Args:
            var (str): Variable name to plot.
            dataset (xarray.DataArray or Dataset): The 2D dataset to be plotted.
            long_name (str, optional): Long descriptive name for the variable. Defaults to None.
            description (str, optional): Description string for saving the plot. Defaults to None.
            dpi (int, optional): Resolution for saved figures. Default is 300.
            title (str, optional): Title for the plot. Auto-generated if None.
            save_format (str or list, optional): Format(s) to save figures in (e.g. 'png', 'pdf', 'svg').
                Default is SAVE_FORMAT.
            vmin (float, optional): Minimum color scale limit. Auto-set if None.
            vmax (float, optional): Maximum color scale limit. Auto-set if None.
            proj (str, optional): Map projection name. Default is "robinson".
            proj_params (dict, optional): Extra parameters for the projection. Defaults to {}.
            transform_first (bool, optional): Whether to transform data before plotting. Default is False.
            cyclic_lon (bool, optional): Whether longitude is cyclic (handles meridian seam). Default is True.
            contour (bool, optional): Overlay filled contours instead of pcolormesh. Default is True.
            coastlines (bool, optional): Draw coastlines. Default is True.
            cbar_label (str, optional): Label for the colorbar. Auto-generated if None.
            units (str, optional): Units of the variable. Used for titles and labels.
            cmap (str or colormap, optional): Colormap to use. Defaults to None.
            data_name (str, optional): File naming label to distinguish saved plots.

        Returns:
            tuple or None: A tuple containing the `(matplotlib.figure.Figure, matplotlib.axes.Axes)`
            objects if plotting succeeds, or `None` if no data is provided or the dataset is completely empty.

        Notes:
            - Titles and colorbar labels are automatically generated if not provided.
            - Uses `self.save_figure` to save figures in the formats specified.
            - Handles both xarray.DataArray and Dataset inputs.
        """
        self.logger.info("Plotting the ensemble computation")
        if dataset is None:
            self.logger.warning("No data given to the ensemble the plotting function")
            return

        # Load the data into the memory
        dataset.load()

        if isinstance(dataset, xr.Dataset):
            dataset = dataset[var]
        if bool(dataset.isnull().all()) or bool((dataset == 0).all()):
            self.logger.warning(f"The map is empty (all NaN or all zero. Skipping the ensemble maps for {var} and {data_name}")
            return

        if long_name is None:
            long_name = dataset.attrs.get("long_name") or var

        if title is None:
            title = TitleBuilder(diagnostic="Ensemble diagnostic", variable=long_name, model=self.model).generate()

        proj = get_projection(proj, **proj_params)

        # mean plot
        if dataset is not None:
            fig, ax = plot_single_map(
                data=dataset,
                proj=proj,
                proj_params=proj_params,
                contour=contour,
                cyclic_lon=cyclic_lon,
                coastlines=coastlines,
                # transform_first=transform_first,
                return_fig=True,
                title=title,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
                # None: the long name and units of the variable
                cbar_label=cbar_label,
                loglevel=self.loglevel,
            )
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            self.logger.debug("Saving 2D ensemble map")
            self.save_figure(var=var, fig=fig, data_name=data_name, description=description, format=save_format, dpi=dpi)
            return fig, ax
        else:
            return

    def plot_ensemble_diff_bias(
        self,
        var: str = None,
        dataset=None,
        ref_dataset=None,
        long_name=None,
        description=None,
        dpi=300,
        title=None,
        save_format=SAVE_FORMAT,
        vmin=None,
        vmax=None,
        proj="robinson",
        proj_params={},
        transform_first=False,
        cyclic_lon=True,
        contour=True,
        coastlines=True,
        cbar_label=None,
        units=None,
        cmap=None,
        data_name=None,
        show_stats=False,
        area=None,
    ):
        """
        Plot the difference (bias) between an ensemble dataset and a reference dataset.

        Generates a 2D bias map on a latitude-longitude grid by computing the difference
        between the primary dataset and the reference dataset. The resulting figure
        can be automatically saved.

        Args:
            var (str): Variable name to plot.
            dataset (xarray.DataArray or Dataset): The primary 2D dataset to be evaluated.
            ref_dataset (xarray.DataArray or Dataset): The reference 2D dataset to compare against.
            long_name (str, optional): Long descriptive name for the variable. Defaults to None.
            description (str, optional): Description string for saving the plot. Defaults to None.
            dpi (int, optional): Resolution for saved figures. Default is 300.
            title (str, optional): Title for the bias plot. Auto-generated if None.
            save_format (str or list, optional): Format(s) to save figures in (e.g. 'png', 'pdf', 'svg').
                Default is SAVE_FORMAT.
            vmin (float, optional): Minimum color scale limit for bias plot. Auto-set if None.
            vmax (float, optional): Maximum color scale limit for bias plot. Auto-set if None.
            proj (str, optional): Map projection. Default is "robinson".
            proj_params (dict, optional): Extra parameters for the projection. Defaults to {}.
            transform_first (bool, optional): Whether to transform data before plotting. Default is False.
            cyclic_lon (bool, optional): Whether longitude is cyclic. Default is True.
            contour (bool, optional): Overlay filled contours instead of pcolormesh. Default is True.
            coastlines (bool, optional): Draw coastlines. Default is True.
            cbar_label (str, optional): Label for the colorbar. Auto-generated if None.
            units (str, optional): Units of the variable. Used for titles and labels.
            cmap (str or colormap, optional): Colormap to use. Defaults to None.
            data_name (str, optional): File naming label to distinguish saved plots.
            show_stats (bool, optional): Show the mean bias and RMSE in the bottom left corner, as the biases
                diagnostic does. Default is False.
            area (xarray.DataArray, optional): Grid cell areas, to weight the statistics. Defaults to None (unweighted).

        Returns:
            tuple or None: A tuple containing the `(matplotlib.figure.Figure, matplotlib.axes.Axes)`
            objects if plotting succeeds, or `None` if data is missing or completely empty.

        Notes:
            - Calculates and plots `dataset - ref_dataset`.
            - The colour scale is symmetric only if vmin or vmax is not given, as in the biases diagnostic.
            - Titles and colorbar labels are automatically generated if not provided.
            - Uses `self.save_figure` to save figures in the formats specified.
        """
        self.logger.info("Plotting the ensemble computation")
        if dataset is not None and ref_dataset is not None:
            self.logger.debug("Data given to the ensemble bias the plotting function")
        else:
            self.logger.warning("No data given to the ensemble bias the plotting function. Skipping plotting maps!")
            return

        # Load the data into the memory
        dataset.load()
        ref_dataset.load()

        if isinstance(dataset, xr.Dataset):
            dataset = dataset[var]
        if bool(dataset.isnull().all()) or bool((dataset == 0).all()):
            self.logger.warning(f"The map is empty (all NaN or all zero. Skipping the ensemble maps for {var} and {data_name}")
            return

        if long_name is None:
            long_name = dataset.attrs.get("long_name") or var

        if title is None:
            title = TitleBuilder(diagnostic="Bias ensemble map", variable=long_name, model=self.model).generate()

        proj = get_projection(proj, **proj_params)

        if isinstance(dataset, xr.Dataset):
            dataset = dataset[var]
        if isinstance(ref_dataset, xr.Dataset):
            ref_dataset = ref_dataset[var]

        # bias plot
        fig, ax = plot_single_map_diff(
            data=dataset,
            data_ref=ref_dataset,
            proj=proj,
            proj_params=proj_params,
            contour=contour,
            cyclic_lon=cyclic_lon,
            coastlines=coastlines,
            # transform_first=transform_first,
            return_fig=True,
            title=title,
            sym=vmin is None or vmax is None,
            vmin_fill=vmin,
            vmax_fill=vmax,
            cbar_label=cbar_label,
            cmap=cmap,
            loglevel=self.loglevel,
        )
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        if show_stats:
            self._add_bias_statistics(ax, var, dataset, ref_dataset, area)
        self.logger.debug("Saving 2D ensemble bias map")
        self.save_figure(var=var, fig=fig, data_name=data_name, description=description, format=save_format, dpi=dpi)
        return fig, ax

    def _add_bias_statistics(self, ax, var, dataset, ref_dataset, area=None):
        """
        Write the mean bias and RMSE in the bottom left corner of the map, as the biases diagnostic does.

        Args:
            ax (matplotlib.axes.Axes): Axes of the map.
            var (str): Variable name.
            dataset (xarray.DataArray): Ensemble mean.
            ref_dataset (xarray.DataArray): Reference.
            area (xarray.DataArray, optional): Grid cell areas. Defaults to None (unweighted statistics).
        """
        if area is None:
            self.logger.warning("Grid areas not provided, unweighted statistics will be computed.")
        stats = StatBias(loglevel=self.loglevel).compute_bias_statistics(
            data=dataset.to_dataset(name=var), data_ref=ref_dataset.to_dataset(name=var), var=var, area=area
        )
        mean_bias = float(stats.mean_bias.values)
        rmse = float(stats.rmse.values)
        units = unit_to_latex(dataset.attrs.get("units", ""))
        text = f"Mean: {mean_bias:.2g}" + (f" {units}" if units else "")
        text += f"\nRMSE: {rmse:.2g}" + (f" {units}" if units else "")
        ax.text(
            0.01,
            0.01,
            text,
            ha="left",
            va="bottom",
            transform=ax.transAxes,
            fontsize="small",
            bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"},
        )
        self.logger.info("Added statistics to plot: Mean=%.2g, RMSE=%.2g", mean_bias, rmse)

    def plot_seasonal(
        self,
        var: str = None,
        dataset=None,
        ref_dataset=None,
        description=None,
        dpi=300,
        title=None,
        save_format=SAVE_FORMAT,
        vmin=None,
        vmax=None,
        proj="robinson",
        proj_params={},
        cyclic_lon=True,
        contour=True,
        cbar_label=None,
        cmap=None,
        data_name=None,
        dim="season",
        panels=None,
        titles=None,
        extent=None,
        figsize=(10, 8),
    ):
        """
        Plot one map per season (DJF, MAM, JJA, SON), or per value of another dimension, in a single figure.

        If a reference is given, each panel shows the difference `dataset - ref_dataset`.

        Args:
            var (str): Variable name to plot.
            dataset (xarray.DataArray or Dataset): Data with the `dim` dimension.
            ref_dataset (xarray.DataArray or Dataset, optional): Reference with the `dim` dimension. Defaults to None.
            description (str, optional): Description string for saving the plot. Defaults to None.
            dpi (int, optional): Resolution for saved figures. Default is 300.
            title (str, optional): Title for the figure. Auto-generated if None.
            save_format (str or list, optional): Format(s) to save figures in (e.g. 'png', 'pdf', 'svg').
                Default is SAVE_FORMAT.
            vmin (float, optional): Minimum color scale limit. Auto-set if None.
            vmax (float, optional): Maximum color scale limit. Auto-set if None.
            proj (str, optional): Map projection name. Default is "robinson".
            proj_params (dict, optional): Extra parameters for the projection. Defaults to {}.
            cyclic_lon (bool, optional): Whether longitude is cyclic. Default is True.
            contour (bool, optional): Plot filled contours instead of pcolormesh. Default is True.
            cbar_label (str, optional): Label for the colorbar. Defaults to the long name and units of the variable.
            cmap (str or colormap, optional): Colormap to use. Defaults to "RdBu_r".
            data_name (str, optional): File naming label to distinguish saved plots.
            dim (str, optional): Dimension to select the panels from. Default is "season".
            panels (list, optional): Values of `dim` to plot. Defaults to the four seasons.
            titles (list[str], optional): Panel titles. Defaults to `panels`.
            extent (list, optional): Map extent [lon_min, lon_max, lat_min, lat_max]. Defaults to None.
            figsize (tuple, optional): Figure size. Default is (10, 8).

        Returns:
            matplotlib.figure.Figure or None: The figure, or None if there is no data to plot.
        """
        self.logger.info("Plotting the seasonal ensemble maps")
        if dataset is None:
            self.logger.warning("No data given to the seasonal ensemble plotting function")
            return None

        if isinstance(dataset, xr.Dataset):
            dataset = dataset[var]
        if isinstance(ref_dataset, xr.Dataset):
            ref_dataset = ref_dataset[var]

        dataset = dataset.load()
        if bool(dataset.isnull().all()) or bool((dataset == 0).all()):
            self.logger.warning("The map is empty (all NaN or all zero). Skipping seasonal maps for %s and %s", var, data_name)
            return None

        panels = SEASONS if panels is None else panels
        maps = [dataset.sel({dim: panel}) for panel in panels]
        if ref_dataset is not None:
            ref_dataset = ref_dataset.load()
            # Keep the long name and units of the variable for the colorbar label
            with xr.set_options(keep_attrs=True):
                maps = [data - ref_dataset.sel({dim: panel}) for data, panel in zip(maps, panels)]

        if title is None:
            title = TitleBuilder(diagnostic="Seasonal ensemble diagnostic", variable=var, model=self.model).generate()

        fig = plot_maps(
            maps=maps,
            proj=get_projection(proj, **proj_params),
            contour=contour,
            cyclic_lon=cyclic_lon,
            sym=ref_dataset is not None and (vmin is None or vmax is None),
            vmin=vmin,
            vmax=vmax,
            return_fig=True,
            title=title,
            title_size=16,
            titles=titles or [str(panel) for panel in panels],
            titles_size=14,
            figsize=figsize,
            extent=extent,
            cbar_label=cbar_label,
            cmap=cmap or "RdBu_r",
            loglevel=self.loglevel,
        )
        self.logger.debug("Saving seasonal ensemble maps")
        self.save_figure(var=var, fig=fig, data_name=data_name, description=description, format=save_format, dpi=dpi)
        return fig
