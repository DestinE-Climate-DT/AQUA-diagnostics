import textwrap

import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.ticker import NullLocator, ScalarFormatter

from aqua.core.data_model import CoordIdentifier
from aqua.core.graphics import ConfigStyle, plot_vertical_profile_diff
from aqua.core.util import unit_to_latex
from aqua.diagnostics.base import SAVE_FORMAT, TitleBuilder

from .base import BaseMixin

# Pressure levels (Pa) labelled on the logarithmic axis of the zonal means
PRESSURE_TICKS = (100000, 50000, 20000, 10000, 5000, 2000, 1000, 500, 200, 100)

VERTICAL_CANDIDATES = ("isobaric", "depth", "height")


class PlotEnsembleZonal(BaseMixin):
    def __init__(
        self,
        diagnostic_product: str = "EnsembleZonal",
        catalog_list: list[str] = None,
        model_list: list[str] = None,
        exp_list: list[str] = None,
        source_list: list[str] = None,
        ref_catalog: str = None,
        ref_model: str = None,
        ref_exp: str = None,
        region: str = None,
        diagnostic_name: str = "ensemble",
        climatology_product: str = None,
        outputdir="./",
        loglevel: str = "WARNING",
    ):
        """
        Class for plotting ensemble zonal mean data.

        This class inherits from `BaseMixin` and provides functionality to
        visualize ensemble datasets as zonal averages. It supports multiple
        catalogs, models, experiments, and sources, and allows specifying a
        region for the analysis. The resulting plots can be saved to a
        specified output directory.

        Args:
            diagnostic_product (str, optional): Name of the diagnostic product.
                Defaults to "EnsembleZonal".
            catalog_list (list[str], optional): List of catalog names. If None,
                assigned to 'None_catalog'.
            model_list (list[str], optional): List of model names. If None,
                assigned to 'None_model'.
            exp_list (list[str], optional): List of experiment names. If None,
                assigned to 'None_exp'.
            source_list (list[str], optional): List of source names. If None,
                assigned to 'None_source'.
            ref_catalog (str, optional): Reference catalog name, used in the output filenames. Defaults to None.
            ref_model (str, optional): Reference model name, used in the output filenames. Defaults to None.
            ref_exp (str, optional): Reference experiment name, used in the output filenames. Defaults to None.
            region (str, optional): Name of the region for zonal averaging. Defaults to None.
            diagnostic_name (str, optional): Name of the diagnostic, first part of the output filenames.
                Defaults to "ensemble".
            climatology_product (str, optional): Product of the plots of the ensemble mean and standard deviation,
                which are climatologies (e.g. ``vertical_climatology``). Defaults to None, for ``diagnostic_product``.
            outputdir (str, optional): Directory path to save plots. Defaults to "./".
            loglevel (str, optional): Logging level. Defaults to "WARNING".

        Attributes:
            diagnostic_product (str): Name of the diagnostic product.
            catalog_list (list[str]): List of catalogs being processed.
            model_list (list[str]): List of models being processed.
            exp_list (list[str]): List of experiments being processed.
            source_list (list[str]): List of sources being processed.
            region (str): Region used for zonal analysis.
            outputdir (str): Output directory for saving plots.
            loglevel (str): Logging level for messages.

        TODO:
            - Add support for sub-region selection.
            - Add optional regridding of input datasets.
            - Include automatic color scale adjustment for multi-model ensembles.
            - Add functionality to overlay observational or reference zonal datasets.
        """
        self.diagnostic_product = diagnostic_product
        self.catalog_list = catalog_list
        self.model_list = model_list
        self.exp_list = exp_list
        self.source_list = source_list
        self.region = region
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
            ref_catalog=ref_catalog,
            ref_model=ref_model,
            ref_exp=ref_exp,
            outputdir=self.outputdir,
        )

    def plot(
        self,
        var: str = None,
        dataset=None,
        data_name=None,
        description=None,
        title=None,
        figure_size=[10, 8],
        cbar_label=None,
        save_format=SAVE_FORMAT,
        dpi=300,
        units=None,
        ylim=(5500, 0),
        countour_levels=20,
        cmap="RdBu_r",
        ylabel="Depth (in m)",
        xlabel="Latitude (in deg North)",
        overwrite=True,
    ):
        """
        Plot zonal averages in Level-Latitude coordinates.

        This method generates contour plots for a given variable on a latitude
        vs. vertical level (Lev) grid. The resulting plots can be automatically
        saved as PNG and/or PDF files.

        Args:
            var (str, optional): Name of the variable to plot. Defaults to None.
            dataset (xarray.DataArray or xarray.Dataset, optional): The 2D zonal dataset
                (vertical level vs. latitude) to be plotted. Defaults to None.
            data_name (str, optional): File naming label to distinguish saved plots
                (e.g., 'mean', 'std'). Defaults to None.
            description (str, optional): Description used for auto-generating the title
                and saving the plots. Defaults to None.
            title (str, optional): Title for the plot. Auto-generated if None. Defaults to None.
            figure_size (list[int], optional): Figure size [width, height]. Defaults to [10, 8].
            cbar_label (str, optional): Label for the colorbar. Defaults to None.
            save_format (str or list, optional): Format(s) to save plots in (e.g., 'png', 'pdf').
                Defaults to SAVE_FORMAT.
            dpi (int, optional): Resolution for saved figures. Defaults to 300.
            units (str, optional): Units of the variable. Defaults to None.
            ylim (tuple, optional): Y-axis limits for the plot (vertical levels).
                Defaults to (5500, 0) for descending depth.
            countour_levels (int, optional): Number of contour levels to plot. Defaults to 20.
            cmap (str, optional): Colormap to use. Defaults to "RdBu_r".
            ylabel (str, optional): Label for y-axis. Defaults to "Depth (in m)".
            xlabel (str, optional): Label for x-axis. Defaults to "Latitude (in deg North)".
            overwrite (bool, optional): Whether to overwrite existing figure files in `save_figure`. Defaults to True.

        Returns:
            tuple or None: A tuple containing the `(matplotlib.figure.Figure, matplotlib.axes.Axes)`
            objects if plotting succeeds, or `None` if no dataset is provided or plotting fails due to
            missing vertical coordinates.

        Notes:
            - Automatically detects vertical coordinates (isobaric, depth, height).
            - Automatically generates titles if not provided.
            - Uses `self.save_figure` to save the plots.
            - Dimensions outside of vertical and latitude are squeezed.
        """
        self.logger.info("Plotting the ensemble computation of ensemble {data_name} zonal-averages for variable {self.var}")

        if title is None:
            title = TitleBuilder(diagnostic=description, model=self.model).generate()
        if dataset is None:
            self.logger.warning("Ensemble Zonal data not provided for plotting. Skipping plotting!")
            return None

        if isinstance(dataset, xr.Dataset):
            dataset = dataset[var]
        self.logger.info(f"Plotting ensemble Zonal-average for {var}")

        # Define the candidate keys in order of preference
        _coords = CoordIdentifier(dataset.coords)
        coords = _coords.identify_coords()

        for k in VERTICAL_CANDIDATES:
            if coords.get(k) is not None:
                vert_coord = coords[k]["name"]
                self.logger.info(f"Vertical coordiante {vert_coord} for {var}")

        # check if a vertical coordinate is found
        if len(vert_coord) is None:
            self.logger.warning(f"Skipping plotting due to missing vertical coordinate for {var}")
            return

        ## do the selection on the first vertical coordinate found
        # if len(vert_coord) > 1:
        #    self.logger.warning("Skipping plotting due to more than one vertical coordinate : %s", vert_coord)
        #    return

        # squeeze all other dimensions if present
        dataset = dataset.squeeze()

        # Apply the AQUA style (fonts) before creating the figure: ConfigStyle calls plt.style.use on init
        ConfigStyle(loglevel=self.loglevel)
        fig = plt.figure(figsize=figure_size)
        ax = fig.add_subplot(1, 1, 1)
        im = ax.contourf(
            dataset["lat"],  # Safely hardcoded to "lat"
            dataset[vert_coord],
            dataset,
            cmap=cmap,
            levels=countour_levels,
            extend="both",
        )
        ax.set_ylim(ylim)
        if vert_coord == "plev":
            # Logarithmic pressure axis, as in the vertical plots of the members, labelled at standard levels
            ax.set_yscale("log")
            low, high = sorted(ax.get_ylim())
            ax.set_yticks([level for level in PRESSURE_TICKS if low <= level <= high])
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        ax.set_facecolor("grey")
        ax.set_title(textwrap.fill(title, width=70, break_on_hyphens=False))
        if cbar_label is None:
            # Long name and units of the variable
            name = dataset.attrs.get("long_name", var)
            units = dataset.attrs.get("units")
            cbar_label = f"{name} [{unit_to_latex(units)}]" if units else name
        cbar = fig.colorbar(im, ax=ax, shrink=0.9, extend="both")
        cbar.set_label(cbar_label)
        self.logger.info("Saving Lev-Lon Zonal-average ensemble-mean as pdf and png")

        # Saving plots
        self.save_figure(
            var=var, fig=fig, data_name=data_name, description=description, format=save_format, overwrite=overwrite, dpi=dpi
        )

        return fig, ax

    def plot_bias(
        self,
        var: str,
        dataset,
        ref_dataset,
        title=None,
        description=None,
        vmin=None,
        vmax=None,
        cmap="RdBu_r",
        nlevels=18,
        lev_name="plev",
        data_name="ensemble_bias_mean",
        save_format=SAVE_FORMAT,
        dpi=300,
    ):
        """
        Plot the bias of the zonal ensemble mean as the vertical bias of the biases diagnostic: shading of the
        difference to the reference on a logarithmic pressure axis, with the ensemble mean as contours.

        Args:
            var (str): Variable name.
            dataset (xarray.DataArray or xarray.Dataset): Zonal ensemble mean (vertical level vs. latitude).
            ref_dataset (xarray.DataArray or xarray.Dataset): Zonal mean of the reference.
            title (str, optional): Title of the plot. Defaults to None.
            description (str, optional): Description saved in the metadata. Defaults to None.
            vmin (float, optional): Minimum of the colour scale. Defaults to None.
            vmax (float, optional): Maximum of the colour scale. Defaults to None.
            cmap (str, optional): Colormap. Defaults to "RdBu_r".
            nlevels (int, optional): Number of colour levels. Defaults to 18, as the biases diagnostic.
            lev_name (str, optional): Name of the vertical coordinate. Defaults to "plev".
            data_name (str, optional): Statistic plotted, for the output names. Defaults to "ensemble_bias_mean".
            save_format (str or list, optional): Format(s) to save the figure in. Defaults to SAVE_FORMAT.
            dpi (int, optional): Resolution of the saved figure. Defaults to 300.

        Returns:
            tuple or None: The ``(figure, axes)`` of the plot, or None if a dataset is missing.
        """
        if dataset is None or ref_dataset is None:
            self.logger.warning("Ensemble mean or reference not provided for the zonal bias of %s. Skipping it!", var)
            return None
        if isinstance(dataset, xr.Dataset):
            dataset = dataset[var]
        if isinstance(ref_dataset, xr.Dataset):
            ref_dataset = ref_dataset[var]

        fig, ax = plot_vertical_profile_diff(
            data=dataset.squeeze(),
            data_ref=ref_dataset.squeeze(),
            var=var,
            lev_name=lev_name,
            vmin=vmin,
            vmax=vmax,
            logscale=True,
            add_contour=True,
            cmap=cmap,
            nlevels=nlevels,
            title=title,
            return_fig=True,
            loglevel=self.loglevel,
        )
        self.save_figure(var=var, fig=fig, data_name=data_name, description=description, format=save_format, dpi=dpi)
        return fig, ax
