from collections import Counter
from typing import Union

import pandas as pd
from matplotlib.ticker import MaxNLocator

from aqua.core.logger import log_configure
from aqua.core.util import pandas_freq_to_string
from aqua.diagnostics.base import SAVE_FORMAT, Diagnostic, OutputSaver

# Plots of a statistic are named as the plots of a realization, with the statistic after "ensemble" in place of
# the realization (e.g. ensemble.mean), so that they sort next to the plots of the members.
# The reference is in the name only if the plot uses it, as for the members.
# The dashboard pairs the figures of the ensemble and of the members by their metadata, not by their names:
# the maps that have no member counterpart carry a "plotted" key, so that they do not share the metadata
# of the bias of the ensemble mean, which is the counterpart of the bias of a member.
# data_name: (statistic in the name, reference in the name, "plotted" metadata)
FIGURE_STATISTICS = {
    "ensemble_mean": ("mean", False, "ensemble_mean"),
    "ensemble_std": ("std", False, "ensemble_std"),
    "ensemble_bias_mean": ("mean", True, None),
    "ensemble_bias_std": ("std", True, "ensemble_bias_std"),
}
# Wording of the statistic in the description of a figure
STATISTIC_NAMES = {"mean": "mean", "std": "standard deviation"}


def _overlapping(labels):
    """True if two neighbouring visible tick labels overlap or nearly touch (gap below a third of their height)."""
    boxes = [label.get_window_extent() for label in labels if label.get_visible() and label.get_text()]
    return any(first.padded(first.height / 6).overlaps(second) for first, second in zip(boxes, boxes[1:]))


def thin_colorbar_ticks(fig, max_ticks=11):
    """
    Use fewer ticks, at round values, on the colorbars of a figure whose tick labels overlap.

    Args:
        fig (matplotlib.figure.Figure): Figure to check.
        max_ticks (int): Most ticks of a colorbar to try first, fewer until the labels do not overlap.
    """
    colorbars = [ax._colorbar for ax in fig.axes if getattr(ax, "_colorbar", None) is not None]
    for nbins in range(max_ticks - 1, 2, -1):
        fig.draw_without_rendering()
        crowded = [
            cbar
            for cbar in colorbars
            if _overlapping(cbar.ax.get_xticklabels() if cbar.orientation == "horizontal" else cbar.ax.get_yticklabels())
        ]
        if not crowded:
            return
        for cbar in crowded:
            cbar.set_ticks(MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]))


class BaseMixin(Diagnostic):
    # Metadata key of the variable of the figures. Sea ice uses "method", as the diagnostic does.
    var_key = "var"
    # Product of the maps of the ensemble mean and standard deviation, which are climatologies, not biases
    # (e.g. annual_climatology next to bias). None keeps diagnostic_product.
    climatology_product = None

    """
    BaseMixin class for managing and saving outputs from the ensemble module.

    This class provides functionality to assign catalog, model, exp, and source
    names, handle None or multi-value cases, and save outputs as figures (PDF, PNG, SVG)
    or NetCDF files. It configures logging for diagnostics and acts as a base
    utility for specific ensemble classes.
    """

    def __init__(
        self,
        diagnostic_name: str = "ensemble",
        diagnostic_product: str = None,
        catalog_list: list[str] = None,
        model_list: list[str] = None,
        exp_list: list[str] = None,
        source_list: list[str] = None,
        ref_catalog: str = None,
        ref_model: str = None,
        ref_exp: str = None,
        region: str = None,
        outputdir: str = "./",
        loglevel: str = "WARNING",
    ):
        """
        Initialize the BaseMixin class.

        Args:
            diagnostic_name (str, optional): Name of the diagnostic. Default is 'ensemble'.
            diagnostic_product (str, optional): Class of the ensemble module (e.g.,
                'EnsembleTimeseries', 'EnsembleLatLon', 'EnsembleZonal'). Default is None.
            catalog_list (list[str], optional): List of catalog names. Default is None.
            model_list (list[str], optional): List of model names. Default is None.
            exp_list (list[str], optional): List of experiment names. Default is None.
            source_list (list[str], optional): List of source names. Default is None.
            ref_catalog (str, optional): Reference catalog for timeseries. Default is None.
            ref_model (str, optional): Reference model for timeseries. Default is None.
            ref_exp (str, optional): Reference experiment for timeseries. Default is None.
            region (str, optional): Region name. Default is None.
            outputdir (str, optional): Output directory path. Default is './'.
            loglevel (str, optional): Logging level. Default is 'WARNING'.

        """
        self.loglevel = loglevel
        self.logger = log_configure(log_name="BaseMixin", log_level=loglevel)
        self.logger.info("Initializing the BaseMixin class")

        self.region = region
        self.diagnostic_name = diagnostic_name
        self.diagnostic_product = diagnostic_product

        # Reference in case of timeseries
        self.ref_catalog = ref_catalog
        self.ref_model = ref_model
        self.ref_exp = ref_exp

        # To handle None case
        self.None_catalog = "ensemble_catalog"
        self.None_model = "ensemble_model"
        self.None_exp = "ensemble_exp"
        self.None_source = "ensemble_source"

        # Multi catalog/model/exp/source
        self.multi_catalog = "multi_catalog"
        self.multi_model = "multi_model"
        self.multi_exp = "multi_exp"
        self.multi_source = "multi_source"

        # Handling catalog name
        self.catalog_list = catalog_list
        if self.catalog_list is None:
            self.logger.info(f"No catalog names given. Assigning it to {self.None_catalog}.")
            self.catalog = self.None_catalog
            self.catalog_list = self.None_catalog
        else:
            if isinstance(self.catalog_list, str):
                self.catalog_list = [self.catalog_list]
            catalog_counts = dict(Counter(self.catalog_list))
            if len(catalog_counts.keys()) <= 1:
                self.logger.info("Catalog name is given. Single model ensemble is given.")
                catalog_str_list = [str(item) for item in self.catalog_list]
                if catalog_str_list[0] is None:
                    catalog_str_list[0] = self.None_catalog
                # if catalog_str_list[0] == "None": catalog_str_list[0] = self.None_catalog
                self.catalog = catalog_str_list[0]
            else:
                self.logger.info(f"Multi model ensemble is given. Assigning catalog name to {self.multi_catalog}")
                self.catalog = self.multi_catalog

        # Handling model name:
        self.model_list = model_list
        if model_list is None:
            self.logger.info(f"No model name is given. Assigning it to {self.None_model}")
            self.model = self.None_model
            self.model_list = self.None_model
        else:
            if isinstance(self.model_list, str):
                self.model_list = [self.model_list]
            model_counts = dict(Counter(self.model_list))
            if len(model_counts.keys()) <= 1:
                self.logger.info("Model name is given. Single model ensemble is given.")
                model_str_list = [str(item) for item in self.model_list]
                if model_str_list[0] == "None":
                    model_str_list[0] = self.None_model
                self.model = model_str_list[0]
            else:
                self.logger.info(f"Multi model ensemble is given. Assigning model name to {self.multi_model}")
                self.model = self.multi_model

        # Handling exp name:
        self.exp_list = exp_list
        if self.exp_list is None:
            self.logger.info(f"No exp name is given. Assigning it to {self.None_exp}")
            self.exp = self.None_exp
            self.exp_list = self.None_exp
        else:
            if isinstance(self.exp_list, str):
                self.exp_list = [self.exp_list]
            exp_counts = dict(Counter(self.exp_list))
            if len(exp_counts.keys()) <= 1:
                self.logger.info("Model name is given. Single-exp ensemble is given.")
                exp_str_list = [str(item) for item in self.exp_list]
                if exp_str_list[0] == "None":
                    exp_str_list[0] = self.None_exp
                self.exp = exp_str_list[0]
            else:
                self.logger.info(f"Multi exp ensemble is given. Assigning exp name to {self.multi_exp}")
                self.exp = self.multi_exp

        # Handling source name:
        self.source_list = source_list
        if source_list is None:
            self.logger.info(f"No source name is given. Assigning it to {self.None_source}")
            self.source = self.None_source
            self.source_list = self.None_source
        else:
            if isinstance(self.source_list, str):
                self.source_list = [self.source_list]
            source_counts = dict(Counter(self.source_list))
            if len(source_counts.keys()) <= 1:
                self.logger.info("Model name is given. Single-source ensemble is given.")
                source_str_list = [str(item) for item in self.source_list]
                if source_str_list[0] == "None":
                    source_str_list[0] = self.None_source
                self.source = source_str_list[0]
            else:
                self.logger.info(f"Multi source ensemble is given. Assigning source name to {self.multi_source}")
                self.source = self.multi_source

        super().__init__(
            catalog=self.catalog,
            model=self.model,
            exp=self.exp,
            source=self.source,
            loglevel=loglevel,
        )
        self.logger.info(f"Outputs will be saved with {self.catalog}, {self.model} and {self.exp}.")
        self.outputdir = outputdir

    def _base_metadata(self, description):
        """Metadata of the outputs: plain strings, with the names of the members in place of "multi_model"."""
        metadata = {"Description": description, "source": self.source}
        for key in ("model", "exp", "source"):
            if getattr(self, key) == f"multi_{key}":
                metadata[key] = ",".join(map(str, getattr(self, f"{key}_list")))
        return metadata

    def save_netcdf(
        self,
        var: str = None,
        freq: str = None,
        diagnostic_product=None,
        description=None,
        data_name=None,
        data=None,
        startdate=None,
        enddate=None,
        overwrite=True,
    ):
        """
        Save data as a NetCDF file using the OutputSaver class.

        This method handles Timeseries, Lat-Lon, and Zonal data. It automatically generates
        metadata including model, experiment, source, region, and optional start/end dates.
        The filename and description are dynamically generated based on the diagnostic,
        catalog, model, experiment, and region.

        Args:
            var (str, optional): Variable name. Defaults to None. If None, uses data.standard_name.
            freq (str, optional): Data frequency (e.g., 'monthly'). Defaults to None.
                For Lat-Lon or Zonal data, this is typically None.
            diagnostic_product (str, optional): Product name for the filename
                (e.g., 'EnsembleTimeseries', 'EnsembleLatLon', 'EnsembleZonal'). Defaults to None.
            description (str, optional): Description to include in metadata. Defaults to an auto-generated string.
            data_name (str, optional): Label for the output file (e.g., 'mean' or 'std'). Defaults to 'data'.
            data (xarray.DataArray, optional): The actual data to save, written as a Dataset. Defaults to None.
            startdate (str or pd.Timestamp, optional): Start date to include in metadata. Defaults to None.
            enddate (str or pd.Timestamp, optional): End date to include in metadata. Defaults to None.

        Notes:
            - If catalog, model, or experiment are not properly set, the output is NOT saved and a log message is generated.
            - Metadata dynamically includes diagnostic name, catalog, model, experiment, source, region, and description.
            - Filenames are automatically generated based on catalog, model, exp, data_name, and variable.
        """
        # In case of Timeseries data
        if data_name is None:
            data_name = "data"
        if var is None:
            var = getattr(data, "standard_name", None)
        extra_keys = {"var": var, "data_name": data_name}
        if freq is not None:
            str_freq = pandas_freq_to_string(freq)
            self.logger.info("%s frequency is given", str_freq)
            if data is None:
                self.logger.error("No %s %s available", str_freq, data_name)
            self.logger.info(
                "Saving %s data for %s to netcdf in %s",
                str_freq,
                self.diagnostic_product,
                self.outputdir,
            )
            extra_keys.update({"freq": str_freq})

        if data.name is None and var is not None:
            data.name = var

        region = self.region if self.region is not None else None
        extra_keys.update({"region": region})

        self.logger.info("Saving %s for %s to netcdf in %s", data_name, self.diagnostic_product, self.outputdir)

        if description is None:
            description = " ".join(
                filter(
                    None,
                    [
                        self.diagnostic_name,
                        self.diagnostic_product,
                        "for",
                        str(self.catalog),
                        "and",
                        str(self.model),
                        "with",
                        str(self.exp),
                        self.region,
                    ],
                )
            )

        metadata = self._base_metadata(description)

        if startdate is not None:
            startdate = pd.Timestamp(startdate)
            startdate = startdate.strftime("%Y-%m-%d")
            metadata.update({"startdate": startdate})
        if enddate is not None:
            enddate = pd.Timestamp(enddate)
            enddate = enddate.strftime("%Y-%m-%d")
            metadata.update({"enddate": enddate})

        if self.catalog is not None and self.model is not None and self.exp is not None:
            outputsaver = OutputSaver(
                diagnostic=self.diagnostic_name,
                # diagnostic_product=self.diagnostic_product,
                catalog=self.catalog,
                model=self.model,
                exp=self.exp,
                catalog_ref=self.ref_catalog,
                model_ref=self.ref_model,
                exp_ref=self.ref_exp,
                realization="ensemble",
                outputdir=self.outputdir,
                loglevel=self.loglevel,
            )
            outputsaver.save_netcdf(
                dataset=data.load().to_dataset(),
                # diagnostic=self.diagnostic_name,
                diagnostic_product=self.diagnostic_product,
                metadata=metadata,
                extra_keys=extra_keys,
                overwrite=overwrite,
            )
        else:
            self.logger.info(f"Output is not saved, please check {self.catalog}, {self.model} and {self.exp}")

    # Save figure
    def save_figure(
        self,
        var,
        fig=None,
        startdate=None,
        enddate=None,
        description=None,
        data_name=None,
        format: Union[str, list] = SAVE_FORMAT,
        dpi=300,
        overwrite=True,
    ):
        """
        Save figure(s) to disk using the OutputSaver class.

        This method supports saving mean and standard deviation figures for a given variable.
        Metadata is automatically generated, including model, experiment, source, region, startdate, enddate,
        and a description. Figures can be saved in various formats like PNG, PDF, or SVG.

        Args:
            var (str): Name of the variable in the dataset.
            fig (matplotlib.figure.Figure, optional): Figure object for the main data. Defaults to None.
            fig_std (matplotlib.figure.Figure, optional): Figure object for standard deviation data. Defaults to None.
            startdate (str or pd.Timestamp, optional): Start date to include in metadata. Defaults to None.
            enddate (str or pd.Timestamp, optional): End date to include in metadata. Defaults to None.
            description (str, optional): Description to include in metadata. Defaults to an auto-generated string.
            format (str or list, optional): Format(s) to save the figure in (e.g. ``'png'``, ``'pdf'``, ``'svg'``).
                Default is `SAVE_FORMAT`.
            dpi (int, optional): Resolution for saved figures. Default is 300.

        Notes:
            - If catalog, model, or experiment are not properly set, figures are NOT saved and a log message is generated.
            - Metadata includes diagnostic name, catalog, model, experiment, source, region, and description.
            - Filenames are automatically generated based on catalog, model, exp, variable,
            and whether it represents a mean or STD.
        """
        # The bias plots keep the ticks set by the diagnostic
        if fig is not None and data_name in ("ensemble_mean", "ensemble_std"):
            thin_colorbar_ticks(fig)

        realization = "ensemble"
        with_ref = True
        diagnostic_product = self.diagnostic_product
        extra_keys = {self.var_key: var}
        plotted = None
        if data_name in FIGURE_STATISTICS:
            statistic, with_ref, plotted = FIGURE_STATISTICS[data_name]
            realization = f"ensemble.{statistic}"
            if not with_ref and self.climatology_product:
                diagnostic_product = self.climatology_product
        elif data_name is not None:
            extra_keys["data"] = data_name

        if description is None and diagnostic_product != self.diagnostic_product:
            # A map of the ensemble mean or STD is a climatology, not the product of the members
            region = f" in the {self.region} region" if self.region else ""
            description = (
                f"Ensemble {STATISTIC_NAMES[statistic]} of the {diagnostic_product.replace('_', ' ')} of {var}{region}. "
                f"Model {self.model}, experiment {self.exp}."
            )
        elif description is None:
            description = " ".join(
                filter(
                    None,
                    [
                        self.diagnostic_name,
                        self.diagnostic_product,
                        "for",
                        str(self.catalog),
                        "and",
                        str(self.model),
                        "with",
                        str(self.exp),
                        self.region,
                    ],
                )
            )

        metadata = self._base_metadata(description)
        if plotted is not None:
            metadata["plotted"] = plotted

        if startdate is not None:
            startdate = pd.Timestamp(startdate)
            startdate = startdate.strftime("%Y-%m-%d")
            metadata.update({"startdate": startdate})
        if enddate is not None:
            enddate = pd.Timestamp(enddate)
            enddate = enddate.strftime("%Y-%m-%d")
            metadata.update({"enddate": enddate})

        if fig is not None:
            outputsaver = OutputSaver(
                diagnostic=self.diagnostic_name,
                # diagnostic_product=self.diagnostic_product,
                catalog=self.catalog,
                model=self.model,
                exp=self.exp,
                catalog_ref=self.ref_catalog if with_ref else None,
                model_ref=self.ref_model if with_ref else None,
                exp_ref=self.ref_exp if with_ref else None,
                realization=realization,
                outputdir=self.outputdir,
                loglevel=self.loglevel,
            )
            if self.region is not None:
                extra_keys.update({"region": self.region})
            outputsaver.save_figure(
                fig,
                diagnostic_product=diagnostic_product,
                extra_keys=extra_keys,
                metadata=metadata,
                extension=format,
                dpi=dpi,
                overwrite=overwrite,
            )
        else:
            self.logger.warning(f"Unable to save the plot for {var} for ensemble {data_name} in {self.diagnostic_product}")
