"""Module for computing trends using xarray."""

import pandas as pd
import xarray as xr

from aqua.core.logger import log_configure
from aqua.core.reader import Trender
from aqua.core.util import DEFAULT_REALIZATION
from aqua.diagnostics.base import Diagnostic
from aqua.diagnostics.base.defaults import DEFAULT_OCEAN_VERT_COORD


class Trends(Diagnostic):
    """Class to compute trends over time."""

    MINIMUM_MONTHS_REQUIRED = 12

    def __init__(
        self,
        model: str,
        exp: str,
        source: str,
        catalog: str = None,
        regrid: str = None,
        startdate: str = None,
        enddate: str = None,
        diagnostic_name: str = "trends",
        vert_coord: str = DEFAULT_OCEAN_VERT_COORD,
        loglevel: str = "WARNING",
    ):
        """Initialize the Trends class.

        Args:
            model (str): Climate model name.
            exp (str): Experiment name.
            source (str): Data source name.
            catalog (str, optional): Path to the data catalog.
            regrid (str, optional): Regridding method.
            startdate (str, optional): Start date for data selection.
            enddate (str, optional): End date for data selection.
            diagnostic_name (str, optional): Name of the diagnostic for filenames. Defaults to "trends".
            vert_coord (str, optional): Name of the vertical dimension coordinate. Defaults to DEFAULT_OCEAN_VERT_COORD.
            loglevel (str, optional): Logging level. Default is "WARNING".

        """
        super().__init__(
            catalog=catalog,
            model=model,
            exp=exp,
            source=source,
            regrid=regrid,
            startdate=startdate,
            enddate=enddate,
            loglevel=loglevel,
        )
        self.logger = log_configure(log_name="Trends", log_level=loglevel)
        self.diagnostic_name = diagnostic_name
        if vert_coord is None:
            vert_coord = DEFAULT_OCEAN_VERT_COORD
        self.vert_coord = vert_coord

        self.trend_coef = None

    def run(
        self,
        outputdir: str = ".",
        overwrite: bool = True,
        region: str = None,
        var: list = ["thetao", "so"],
        dim_mean: type = None,
        reader_kwargs: dict = {},
        save_netcdf: bool = True,
    ):
        """Run the trend analysis workflow.

        Args:
            outputdir (str, optional): Directory to save output files. Default is current directory.
            overwrite (bool, optional): If True, overwrite existing files. Default is True.
            region (str, optional): Geographical region for analysis.
            var (list, optional): List of variable names to analyze. Default is ['thetao', 'so'].
            dim_mean (str or list, optional): Dimension(s) over which to compute the mean. Default is None.
            reader_kwargs (dict, optional): Additional keyword arguments for the data reader. Default is {}.
            save_netcdf (bool, optional): Whether to save the trend coefficients as a netcdf file. Default is True.

        """
        self.logger.info("Starting trend analysis workflow")
        super().retrieve(var=var, reader_kwargs=reader_kwargs, months_required=self.MINIMUM_MONTHS_REQUIRED)
        self._fix_vert_coord_units()
        # self.data = self.data.chunk(chunks={"time": 12, "level": 1})  # this is needed to avoid a too large graph

        self.data, self.region = self.select_region(data=self.data, region=region, dim_mean=dim_mean)
        self.logger.info("Computing trend coefficients")
        self.trend_coef = self.compute_trend(data=self.data)
        if save_netcdf:
            self.save_netcdf(outputdir=outputdir, overwrite=overwrite)

    def load(
        self,
        diagnostic_product: str = "trend",
        outputdir: str = ".",
        region: str = None,
        reader_kwargs: dict = {},
    ):
        """Populate the trend coefficients from the netcdf file written by a previous run.

        A missing file leaves the result untouched, so that load can be called both before run,
        to keep a previous result, and after it, or alone to plot without recomputing anything.
        If startdate or enddate is set, a file computed over a different period is not loaded.

        Args:
            diagnostic_product (str, optional): Product type for filenames. Default is "trend".
            outputdir (str, optional): Directory where the data was saved. Default is current directory.
            region (str, optional): Geographical region given to run. Default is None, the global data.
            reader_kwargs (dict, optional): The Reader keyword arguments of the run, to match its realization.

        """
        self.realization = reader_kwargs.get("realization", DEFAULT_REALIZATION)
        # run names the file after the region long name, which is resolved here without any data access
        self.region = self._set_region(region=region)[0] if region else "global"

        data = self.load_netcdf(
            diagnostic=self.diagnostic_name,
            diagnostic_product=diagnostic_product,
            outputdir=outputdir,
            # Same keys as save_netcdf, otherwise the file is not found
            extra_keys={"region": self.region},
            startdate=self.startdate,
            enddate=self.enddate,
        )
        if data is not None:
            self.trend_coef = data

    def select_region(self, data, region=None, drop=True, dim_mean=None):
        """Select a region and optionally compute mean over specified dimensions.

        Args:
            data (xr.Dataset): Input dataset.
            region (str, optional): Geographical region to select.
            drop (bool, optional): Whether to drop coordinates outside the region. Default is True.
            dim_mean (str or list, optional): Dimension(s) over which to compute the mean.

        Returns:
            tuple: (data, region) - Processed data and region name.

        """
        # If a region is specified, apply area selection to self.data
        if region:
            res_dict = super().select_region(data=data, region=region, drop=True)
            lat_limits = res_dict["lat_limits"]
            lon_limits = res_dict["lon_limits"]
            data = res_dict["data"]
            region = res_dict["region"]
        else:
            self.logger.debug("No region specified, using global data")
            region = "global"
            lat_limits = None
            lon_limits = None

        # If a dimension mean is specified, compute the mean over that dimension
        # otherwise use the data as is, with a region selection if applied
        if dim_mean:
            self.logger.debug("Averaging data over dimension: %s", dim_mean)
            data = self.reader.fldmean(data, dim=dim_mean, lat=lat_limits, lon=lon_limits)
        return data, region

    def adjust_trend_for_time_frequency(self, trend, y_array):
        """Adjust trend values based on the time frequency of the data.

        Args:
            trend (xr.DataArray): Trend values to adjust.
            y_array (xr.DataArray): Original data array with time coordinate.

        Returns:
            xr.DataArray: Adjusted trend values.

        """
        self.logger.debug("Adjusting trend for time frequency")
        time_frequency = y_array["time"].to_index().inferred_freq

        if time_frequency is None:
            self.logger.debug("Time frequency not inferred, checking for monthly data")
            time_index = pd.to_datetime(y_array["time"].values)
            time_diffs = time_index[1:] - time_index[:-1]
            is_monthly = all(time_diff.days >= 28 for time_diff in time_diffs)
            if is_monthly:
                time_frequency = "MS"
                self.logger.debug("Data inferred as monthly")
            else:
                self.logger.error("Unable to determine time frequency")
                raise ValueError("The frequency of the data must be in Daily/Monthly/Yearly")

        if time_frequency == "MS":
            self.logger.debug("Monthly data detected, scaling trend by 12")
            trend = trend * 12
        elif time_frequency == "H":
            self.logger.debug("Hourly data detected, scaling trend by 24*30*12")
            trend = trend * 24 * 30 * 12
        elif time_frequency in ("Y", "YE-DEC"):
            self.logger.debug("Yearly data detected, no scaling applied")
            trend = trend
        else:
            self.logger.error("Unsupported time frequency: %s", time_frequency)
            raise ValueError(f"The frequency: {time_frequency} of the data must be in Daily/Monthly/Yearly")

        units = trend.attrs.get("units", "")
        trend.attrs["units"] = f"{units}/year" if units else "per year"
        self.logger.debug("Trend units updated to: %s", trend.attrs["units"])
        return trend

    def compute_trend(self, data: xr.DataArray | xr.Dataset):
        """Compute linear trend coefficients over time.

        Args:
            data (xr.DataArray or xr.Dataset): Input data with a time dimension.

        Returns:
            xr.DataArray or xr.Dataset: Trend coefficients adjusted for time frequency.

        """
        trend_init = Trender()
        trend_data = trend_init.coeffs(data, dim="time", skipna=True, normalize=True)
        trend_data = trend_data.sel(degree=1)
        trend_dict = {}
        for var in data.data_vars:
            self.logger.debug("Adjusting trend for variable: %s", var)
            trend_data[var].attrs = data[var].attrs
            trend_dict[var] = self.adjust_trend_for_time_frequency(trend_data[var], data)
        trend_data = xr.Dataset(trend_dict)
        trend_data.attrs = data.attrs
        trend_data.attrs["AQUA_region"] = self.region
        trend_data.attrs["product"] = "Calculated trend coefficients"

        self.logger.debug("Loading trend data in memory")
        trend_data.load()
        return trend_data

    def _fix_vert_coord_units(self):
        """Normalize vertical coordinate units and validate they are in metres."""
        units = self.data[self.vert_coord].attrs.get("units")
        if not units:
            self.logger.warning("No units found for %s, assuming metres", self.vert_coord)
        # HACK: some LRA datasets have levels in 'NEMO model layers' (also non NEMO models due to multi-IO)
        if not units or units == "NEMO model layers":
            self.data[self.vert_coord].attrs["units"] = "m"
        super()._check_data(data=self.data[self.vert_coord], var=self.vert_coord, units="m")
        self.logger.debug("Data retrieved successfully")

    def save_netcdf(
        self,
        diagnostic_product: str = "trend",
        outputdir: str = ".",
        overwrite: bool = True,
    ):
        """Save trend coefficients to a NetCDF file.

        Args:
            diagnostic (str, optional): Diagnostic name for filenames. Default is "trends".
            diagnostic_product (str, optional): Product type for filenames. Default is "spatial_trend".
            region (str, optional): Geographical region for analysis.
            outputdir (str, optional): Directory to save output files. Default is current directory.
            overwrite (bool, optional): If True, overwrite existing files. Default is True.

        """
        self.logger.info("Saving trend coefficients to NetCDF file")
        super().save_netcdf(
            diagnostic=self.diagnostic_name,
            diagnostic_product=diagnostic_product,
            outputdir=outputdir,
            overwrite=overwrite,
            data=self.trend_coef,
            # load builds the same keys
            extra_keys={"region": self.region},
        )
