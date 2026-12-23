from typing import Union

import xarray as xr

from aqua.core.graphics import plot_seasonalcycle
from aqua.core.util import get_realizations, time_to_string, to_list
from aqua.diagnostics.base import SAVE_FORMAT

from .base import PlotBaseMixin


class PlotSeasonalCycles(PlotBaseMixin):
    def __init__(
        self,
        diagnostic_name: str = "seasonalcycles",
        monthly_data=None,
        ref_monthly_data=None,
        std_monthly_data=None,
        loglevel: str = "WARNING",
    ):
        """
        Initialize the PlotSeasonalCycles class.
        This class is used to plot seasonal cycles data previously processed
        by the SeasonalCycles class.

        Args:
            diagnostic_name (str): The name of the diagnostic. Used for logger and filenames. Default is 'seasonalcycles'.
            monthly_data (list): List of monthly data arrays.
            ref_monthly_data (xr.DataArray): Reference monthly data array.
            std_monthly_data (xr.DataArray): Standard deviation monthly data array.
            loglevel (str): Logging level. Default is 'WARNING'.
        """
        super().__init__(loglevel=loglevel, diagnostic_name=diagnostic_name)

        # TODO: support ref list
        self.monthly_data = to_list(monthly_data)
        self.ref_monthly_data = (
            ref_monthly_data
            if isinstance(ref_monthly_data, xr.DataArray)
            else ref_monthly_data[0]
            if isinstance(ref_monthly_data, list)
            else None
        )
        self.std_monthly_data = (
            std_monthly_data
            if isinstance(std_monthly_data, xr.DataArray)
            else std_monthly_data[0]
            if isinstance(std_monthly_data, list)
            else None
        )

        self.len_data, self.len_ref = len(self.monthly_data), 1 if self.ref_monthly_data is not None else 0

        # Filling them
        self.get_data_info()

    def run(self, outputdir: str = "./", overwrite: bool = True, dpi: int = 300, format: Union[str, list] = SAVE_FORMAT):
        """
        Run the PlotTimeseries class.

        Args:
            outputdir (str): Output directory to save the plot.
            overwrite (bool): If True, overwrite the plot even if it already exists.
            dpi (int): Dots per inch for the plot.
            format (str or list): Format(s) to save the figure. Default is SAVE_FORMAT.
        """

        self.logger.info("Running PlotSeasonalCycles")
        data_label = self.set_data_labels()
        ref_label = self.set_ref_label()
        description = self.set_description()
        title = self.set_title()
        fig, _ = self.plot_seasonalcycles(data_labels=data_label, ref_label=ref_label, title=title)
        self.save_plot(fig, description=description, overwrite=overwrite, outputdir=outputdir, dpi=dpi, format=format)
        self.logger.info("PlotSeasonalCycles completed successfully")

    def get_data_info(self):
        """
        We extract the data needed for labels, description etc
        from the data arrays attributes.

        The attributes are:
        - AQUA_catalog
        - AQUA_model
        - AQUA_exp
        - AQUA_startdate
        - AQUA_enddate
        - AQUA_std_startdate
        - AQUA_std_enddate
        - AQUA_region
        - short_name
        - long_name
        - units
        """
        if self.monthly_data is not None:
            # Make a list from the data array attributes
            self.catalogs = [d.AQUA_catalog for d in self.monthly_data]
            self.models = [d.AQUA_model for d in self.monthly_data]
            self.exps = [d.AQUA_exp for d in self.monthly_data]
            self.region = self.monthly_data[0].AQUA_region if hasattr(self.monthly_data[0], "AQUA_region") else None
            self.short_name = self.monthly_data[0].short_name if hasattr(self.monthly_data[0], "short_name") else None
            self.long_name = self.monthly_data[0].long_name if hasattr(self.monthly_data[0], "long_name") else None
            self.units = self.monthly_data[0].units if hasattr(self.monthly_data[0], "units") else None
            self.startdate = [
                d.AQUA_startdate if hasattr(d, "AQUA_startdate") else time_to_string(d.time.values[0], format="%Y-%m")
                for d in self.monthly_data
            ]
            self.enddate = [
                d.AQUA_enddate if hasattr(d, "AQUA_enddate") else time_to_string(d.time.values[-1], format="%Y-%m")
                for d in self.monthly_data
            ]
            self.realizations = get_realizations(self.monthly_data)
        self.logger.debug(f"Catalogs: {self.catalogs}")
        self.logger.debug(f"Models: {self.models}")
        self.logger.debug(f"Experiments: {self.exps}")

        # HACK: if the region is global, we do not want to include it in the title and description, so we set it to None
        if self.region == "global":
            self.region = None
        self.logger.debug(f"Region: {self.region}")

        if self.ref_monthly_data is not None:
            # Make a list from the data array attributes
            self.ref_catalogs = self.ref_monthly_data.AQUA_catalog
            self.ref_models = self.ref_monthly_data.AQUA_model
            self.ref_exps = self.ref_monthly_data.AQUA_exp
            self.ref_startdate = (
                self.ref_monthly_data.AQUA_startdate
                if hasattr(self.ref_monthly_data, "AQUA_startdate")
                else time_to_string(self.ref_monthly_data.time.values[0], format="%Y-%m")
            )
            self.ref_enddate = (
                self.ref_monthly_data.AQUA_enddate
                if hasattr(self.ref_monthly_data, "AQUA_enddate")
                else time_to_string(self.ref_monthly_data.time.values[-1], format="%Y-%m")
            )
            self.logger.debug(f"Reference: {self.ref_catalogs} {self.ref_models} {self.ref_exps}")

        if self.std_monthly_data is not None:
            self.std_startdate = getattr(self.std_monthly_data, "AQUA_std_startdate", None)
            self.std_enddate = getattr(self.std_monthly_data, "AQUA_std_enddate", None)
            self.logger.debug(f"Standard deviation dates: {self.std_startdate} - {self.std_enddate}")

    def set_title(self):
        """
        Set the title for the plot.

        Returns:
            title (str): Title for the plot.
        """
        return super().set_title(diagnostic="Seasonal cycle")

    def set_description(self):
        """
        Set the caption for the plot.
        The caption is extracted from the data arrays attributes and the
        reference data arrays attributes.
        The caption is stored as 'Description' in the metadata dictionary.

        Returns:
            description (str): Caption for the plot.
        """
        return super().set_description(diagnostic="Seasonal cycle")

    def plot_seasonalcycles(self, data_labels=None, ref_label=None, title=None):
        """
        Plot the seasonal cycle using the plot_seasonalcycle function.

        Args:
            data_labels (list): List of data labels.
            ref_label (str): Reference label.
            title (str): Title of the plot.

        Returns:
            fig (matplotlib.figure.Figure): Figure object.
            ax (matplotlib.axes.Axes): Axes object.
        """
        fig, ax = plot_seasonalcycle(
            data=self.monthly_data,
            ref_data=self.ref_monthly_data,
            std_data=self.std_monthly_data,
            data_labels=data_labels,
            ref_label=ref_label,
            title=title,
            legend_fontsize="medium",  # single-panel figure: larger legend than in panels of a grid
            loglevel=self.loglevel,
        )

        return fig, ax

    def save_plot(
        self,
        fig,
        description: str | None = None,
        overwrite: bool = True,
        outputdir: str = "./",
        dpi: int = 300,
        format: Union[str, list] = SAVE_FORMAT,
    ):
        """
        Save the plot to a file.

        Args:
            fig (matplotlib.figure.Figure): Figure object.
            description (str, optional): Description of the plot.
            overwrite (bool): If True, overwrite the plot even if it already exists.
            outputdir (str): Output directory to save the plot.
            dpi (int): Dots per inch for the plot.
            format (str or list): Format(s) to save the figure. Default is SAVE_FORMAT.
        """
        super().save_plot(
            fig,
            description=description,
            overwrite=overwrite,
            outputdir=outputdir,
            dpi=dpi,
            format=format,
            diagnostic_product="seasonalcycles",
        )
