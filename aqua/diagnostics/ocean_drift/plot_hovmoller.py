"""Module for plotting Hovmoller diagrams and timeseries from ocean drift diagnostics."""

import numpy as np
import xarray as xr
from matplotlib import colormaps

from aqua.core.logger import log_configure
from aqua.core.util import get_realizations, time_to_string, unit_to_latex
from aqua.diagnostics.base import SAVE_FORMAT, OutputSaver, TitleBuilder
from aqua.diagnostics.base.defaults import DEFAULT_OCEAN_VERT_COORD

from .multiple_hovmoller import plot_multi_hovmoller
from .multiple_timeseries import plot_multi_timeseries

# Fixed color limits of the Hovmoller panels
DEFAULT_CBAR_LIMITS = {
    "thetao": {
        "full": (270, 300),
        "anom_t0": (-1, 1),
        "anom_tmean": (-1, 1),
        "std_anom_t0": (-5, 5),
        "std_anom_tmean": (-3, 3),
    },
    "so": {
        "full": (33, 37),
        "anom_t0": (-0.2, 0.2),
        "anom_tmean": (-0.2, 0.2),
        "std_anom_t0": (-5, 5),
        "std_anom_tmean": (-3, 3),
    },
}

# Contour levels of the anomalies in physical units, as fractions of their color limit: the uneven
# spacing shows the small deep anomalies next to the large ones of the surface
LOG_LEVEL_FRACTIONS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1)

# Colormaps of the Hovmoller panels: sequential for the full values, diverging for the anomalies,
# from the same color family for each variable
FULL_CMAPS = {"thetao": "plasma", "so": "YlGnBu"}
ANOMALY_CMAPS = {"thetao": "RdBu_r", "so": "BrBG"}
DEFAULT_FULL_CMAP = "YlGnBu"
DEFAULT_ANOMALY_CMAP = "PuOr_r"

# Fraction of each end of the anomaly colormap that colours the timeseries lines, leaving out its pale center
LINE_CMAP_END = 0.25


class PlotHovmoller:
    """Class for plotting Hovmoller diagrams and timeseries from AQUA ocean drift diagnostics.

    This class provides methods to generate, customize, and save Hovmoller and timeseries plots
    using xarray datasets and AQUA conventions. It handles metadata extraction, plot styling,
    and output file management.
    """

    def __init__(
        self,
        data: list[xr.Dataset],
        diagnostic_name: str = "oceandrift",
        vert_coord: str = DEFAULT_OCEAN_VERT_COORD,
        outputdir: str = ".",
        loglevel: str = "WARNING",
    ):
        """Initialize the PlotHovmoller class.

        Args:
            data (list[xr.Dataset]): List of xarray datasets containing the data to be plotted
            diagnostic_name (str): Name of the diagnostic, default is "oceandrift"
            vert_coord (str): Name of the vertical dimension coordinate, default is "level"
            outputdir (str): Directory where the output will be saved, default is current directory
            loglevel (str): Logging level, default is "WARNING"

        """
        self.data = data

        self.loglevel = loglevel
        self.logger = log_configure(self.loglevel, "PlotHovmoller")

        self.diagnostic = diagnostic_name
        self.vert_coord = vert_coord
        self.vars = list(self.data[0].data_vars)
        self.logger.debug("Variables in data: %s", self.vars)

        # Getting metadata from the first dataset
        self.catalog = self.data[0][self.vars[0]].AQUA_catalog
        self.model = self.data[0][self.vars[0]].AQUA_model
        self.startdate = self.data[0].time[0].values
        self.enddate = self.data[0].time[-1].values
        self.exp = self.data[0][self.vars[0]].AQUA_exp
        self.region = self.data[0].AQUA_region
        self.levels = None  # To be set when plotting timeseries
        self.realizations = get_realizations(self.data[0][self.vars[0]])

        self.outputsaver = OutputSaver(
            diagnostic=self.diagnostic,
            catalog=self.catalog,
            model=self.model,
            exp=self.exp,
            outputdir=outputdir,
            realization=self.realizations,
            loglevel=self.loglevel,
        )

    def plot_hovmoller(
        self, overwrite: bool = True, save_format: list = SAVE_FORMAT, dpi: int = 300, cbar_limits: dict = None
    ):
        """Plot the Hovmoller diagram for the given data.

        This method sets the title, description, texts, color limits and colormaps for the plot.
        It then calls the `plot_multi_hovmoller` function to create the plot and
        saves it using the `OutputSaver`.

        Args:
            overwrite (bool): Whether to overwrite the output, default is True.
            save_format (str or list): List of formats to save the figure. Default is SAVE_FORMAT.
            dpi (int): Dots per inch for the saved figure. Default is 300.
            cbar_limits (dict, optional): Color limits as {var: {drift_type: (vmin, vmax)}},
                replacing the matching entries of DEFAULT_CBAR_LIMITS.

        Returns:
            None

        """
        self.set_suptitle(content="Hovmöller")
        self.set_title()
        self.set_description(
            content="Hovmöller plot of temperature (left column) and salinity (right column) of spatially averaged"
        )
        self.set_texts()
        self.set_units_labels()
        self.set_cbar_limits(cbar_limits)
        self.set_cmaps()
        self.logger.debug("Plotting Hovmöller for variables: %s", self.vars)
        fig = plot_multi_hovmoller(
            maps=self.data,
            variables=self.vars,
            loglevel=self.loglevel,
            title=self.suptitle,
            titles=self.title_list,
            vmin=self.vmin,
            vmax=self.vmax,
            levels=self.cbar_levels,
            cmap=self.cmap,
            cbar_labels=self.units_labels,
            text=self.texts,
        )

        self.save_plot(
            fig,
            diagnostic_product="hovmoller",
            extra_keys={"region": self.region},
            metadata={"description": self.description},
            overwrite=overwrite,
            dpi=dpi,
            format=save_format,
        )

    def plot_timeseries(self, levels: list = None, overwrite: bool = True, save_format: list = SAVE_FORMAT, dpi: int = 300):
        """Plot the timeseries for the given data.

        This method sets the title, description, line colours and texts for the plot.
        It then calls the `plot_multi_timeseries` function to create the plot and
        saves it using the `OutputSaver`.

        Args:
            levels (list, optional): List of levels to plot. Default is None.
            overwrite (bool): Whether to overwrite the output, default is True.
            save_format (list): List of formats to save the figure. Default is SAVE_FORMAT.
            dpi (int): Dots per inch for the saved figure. Default is 300.

        Returns:
            None

        """
        self.levels = levels
        self.set_levels()
        self.set_data_for_levels()
        self.set_suptitle(content="Time series")
        self.set_title()
        self.set_description(
            content="Time series of temperature (left column) and salinity (right column)"
            " at multiple depths, spatially averaged"
        )
        self.set_texts()
        self.set_units_labels(std_label="Standardized anomalies")
        self.set_line_plot_colours()
        self.logger.debug("Plotting Timeseries for variables: %s", self.vars)
        fig = plot_multi_timeseries(
            maps=self.timeseries_data,
            levels=self.timeseries_labels,
            line_plot_colours=self.line_plot_colours,
            variables=self.vars,
            vert_coord=self.vert_coord,
            loglevel=self.loglevel,
            title=self.suptitle,
            titles=self.title_list,
            ylabels=self.units_labels,
            text=self.texts,
        )

        self.save_plot(
            fig,
            diagnostic_product="timeseries",
            extra_keys={"region": self.region},
            metadata={"description": self.description},
            overwrite=overwrite,
            dpi=dpi,
            format=save_format,
        )

    def set_levels(self):
        """Set the levels and corresponding labels for timeseries plots."""
        level_unit = self.data[0][self.vert_coord].attrs["units"]
        if self.levels is None:
            self.levels = [0, 100, 300, 600, 1000, 2000, 4000]
        self.timeseries_labels = [f"{level} {level_unit}" for level in self.levels]

    def set_data_for_levels(self):
        """Extract the data at the specified depth levels, leaving the full profiles in self.data."""
        self.logger.debug("Setting data for levels: %s", self.levels)
        new_data_list = []
        for _, data in enumerate(self.data):
            new_data_level_list = []
            for level in self.levels:
                self.logger.debug("Extracting data for level: %s", level)
                # Interpolate the data to the specified levels
                if level == 0:
                    new_data = data.isel({self.vert_coord: 0})
                else:
                    new_data = data.interp({self.vert_coord: level}, method="nearest")
                new_data_level_list.append(new_data)
            merged_data = xr.concat(new_data_level_list, dim=self.vert_coord, coords="different", compat="equals")
            new_data_list.append(merged_data)
        self.timeseries_data = new_data_list

    def set_line_plot_colours(self):
        """Set the line colours of each variable from the ends of its Hovmoller anomaly colormap.

        The shallow half of the levels takes the end of the positive anomalies and the deep half the other one,
        both from the darkest color inwards.
        """
        nlev = len(self.levels)
        n_shallow = nlev // 2
        positions = np.concatenate(
            [np.linspace(0, LINE_CMAP_END, n_shallow), 1 - np.linspace(0, LINE_CMAP_END, nlev - n_shallow)[::-1]]
        )
        self.line_plot_colours = {}
        for var in self.vars:
            cmap = colormaps[ANOMALY_CMAPS.get(var, DEFAULT_ANOMALY_CMAP)].reversed()
            self.line_plot_colours[var] = [cmap(position) for position in positions]

    def set_suptitle(self, content: str = None):
        """Set the suptitle for the Hovmoller plot."""
        self.suptitle = TitleBuilder(
            diagnostic=f"{content} plot", regions=self.region, model=self.model, exp=self.exp
        ).generate()
        self.logger.debug(f"Suptitle set to: {self.suptitle}")

    def set_title(self):
        """Set the title for each subplot panel."""
        self.title_list = []
        for j in range(len(self.data)):
            for _, var in enumerate(self.vars):
                if j == 0:
                    title = self.data[j][var].attrs.get("long_name", var)
                else:
                    title = None
                self.title_list.append(title)
        self.logger.debug("Title list set to: %s", self.title_list)

    def set_description(self, content: str = None):
        """Set the description for the Hovmoller plot."""
        self.description = f"{content} over {self.region} for experiment {self.model} {self.exp}"
        self.description += (
            f" (from {time_to_string(self.startdate, format='%Y-%m')} to {time_to_string(self.enddate, format='%Y-%m')})."
        )
        self.description += (
            " The first row of the plot shows the full values,"
            " the second row shows the anomalies from the initial time,"
            " the third row shows the standardized anomalies from the initial time."
        )

    def set_texts(self):
        """Set the text annotations for each subplot panel based on drift type."""
        type_label_mapping = {
            "full": "Full values",
            "anom_t0": "Anomalies from t0",
            "std_anom_t0": "Standardized anomalies from t0",
            "anom_tmean": "Anomalies from time mean",
            "std_anom_tmean": "Standardized anomalies from time mean",
        }

        self.texts = []
        for _, data in enumerate(self.data):
            for j, _ in enumerate(self.vars):
                if j == 0:
                    odrift_type = data.attrs.get("AQUA_ocean_drift_type", "NA")
                    descr_label = type_label_mapping.get(odrift_type, odrift_type)
                    self.texts.append(descr_label)
                else:
                    self.texts.append(None)
        self.logger.debug("Texts set to: %s", self.texts)

    def set_units_labels(self, std_label: str = None):
        """Set the units label of each subplot panel, None for dimensionless data.

        Args:
            std_label (str, optional): Label of the standardised panels in place of their units. Default is None.
        """
        self.units_labels = []
        for data in self.data:
            standardised = data.attrs.get("AQUA_ocean_drift_type", "").startswith("std_")
            for var in self.vars:
                units = data[var].attrs.get("units", "")
                if units and str(units).strip() not in ("1", "dimensionless"):
                    self.units_labels.append(unit_to_latex(units))
                else:
                    self.units_labels.append(std_label if standardised else None)
        self.logger.debug("Units labels set to: %s", self.units_labels)

    def set_cbar_limits(self, cbar_limits: dict = None):
        """Set the fixed color limits of each subplot panel from its variable and drift type.

        Panels without limits, in cbar_limits or in DEFAULT_CBAR_LIMITS, are scaled on their data.
        The limits of the anomalies are always centered on zero, and the anomalies in physical
        units get the uneven contour levels of LOG_LEVEL_FRACTIONS (None for the evenly spaced ones).

        Args:
            cbar_limits (dict, optional): Color limits as {var: {drift_type: (vmin, vmax)}},
                replacing the matching entries of DEFAULT_CBAR_LIMITS.
        """
        cbar_limits = cbar_limits or {}
        self.vmin = []
        self.vmax = []
        self.cbar_levels = []
        for data in self.data:
            drift_type = data.attrs.get("AQUA_ocean_drift_type")
            for var in self.vars:
                limits = cbar_limits.get(var, {}).get(drift_type) or DEFAULT_CBAR_LIMITS.get(var, {}).get(drift_type)
                levels = None
                if drift_type != "full":
                    half = max(abs(limit) for limit in limits) if limits else float(abs(data[var]).max())
                    limits = (-half, half)
                    if drift_type.startswith("anom"):
                        positive = [half * fraction for fraction in LOG_LEVEL_FRACTIONS]
                        levels = [-level for level in reversed(positive)] + positive
                vmin, vmax = limits if limits else (None, None)
                self.vmin.append(vmin)
                self.vmax.append(vmax)
                self.cbar_levels.append(levels)
        self.logger.debug("Color limits set to: vmin %s, vmax %s", self.vmin, self.vmax)

    def set_cmaps(self):
        """Set the colormap of each subplot panel: sequential for the full values, diverging for the anomalies."""
        self.cmap = []
        for data in self.data:
            full = data.attrs.get("AQUA_ocean_drift_type") == "full"
            for var in self.vars:
                if full:
                    self.cmap.append(FULL_CMAPS.get(var, DEFAULT_FULL_CMAP))
                else:
                    self.cmap.append(ANOMALY_CMAPS.get(var, DEFAULT_ANOMALY_CMAP))
        self.logger.debug("Colormaps set to: %s", self.cmap)

    def save_plot(
        self,
        fig,
        diagnostic_product: str = None,
        extra_keys: dict = None,
        metadata: dict = None,
        overwrite: bool = True,
        dpi: int = 300,
        format: str = SAVE_FORMAT,
    ):
        """Save the plot to a file.

        Args:
            fig (matplotlib.figure.Figure): The figure to be saved.
            diagnostic_product (str): The name of the diagnostic product. Default is None.
            extra_keys (dict): Extra keys to be used for the filename (e.g. season). Default is None.
            overwrite (bool): If True, existing output files will be overwritten. Default is True.
            dpi (int): The dpi of the figure. Default is 300.
            format (str or list): Format(s) to save the figure. Default is SAVE_FORMAT.
            metadata (dict): The metadata to be used for the figure. Default is None.
                             They will be complemented with the metadata from the outputsaver.
                             We usually want to add here the description of the figure.

        """
        self.outputsaver.save_figure(
            fig,
            diagnostic_product=diagnostic_product,
            extra_keys=extra_keys,
            metadata=metadata,
            overwrite=overwrite,
            dpi=dpi,
            extension=format,
        )
