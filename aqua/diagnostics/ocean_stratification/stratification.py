"""Module for computing ocean stratification diagnostics."""

import calendar

import dask
import xarray as xr

from aqua.core.logger import log_configure
from aqua.core.util import DEFAULT_REALIZATION, to_list
from aqua.diagnostics.base import Diagnostic
from aqua.diagnostics.base.defaults import DEFAULT_OCEAN_VERT_COORD

from .compute_mld import compute_mld_cont
from .compute_rho import compute_rho
from .convert_variables import convert_so, convert_thetao


class Stratification(Diagnostic):
    """Diagnostic class for analyzing ocean stratification.

    Args:
        catalog (str, optional): Path to the data catalog (e.g., intake-esm catalog).
        model (str, optional): Name of the climate model to analyze.
        exp (str, optional): Experiment name (e.g., 'historical', 'ssp585').
        source (str, optional): Data source (e.g., 'CMIP6', 'OBS').
        regrid (str, optional): Regridding method or target grid (e.g., '1x1', 'nearest').
        startdate (str, optional): Start date of the analysis period (format: 'YYYY-MM-DD').
        enddate (str, optional): End date of the analysis period (format: 'YYYY-MM-DD').
        loglevel (str, optional): Logging level. Defaults to "WARNING".

    Attributes:
        logger (logging.Logger): Configured logger for the diagnostic.

    """

    MINIMUM_MONTHS_REQUIRED = 12

    def __init__(
        self,
        catalog: str = None,
        model: str = None,
        exp: str = None,
        source: str = None,
        regrid: str = None,
        startdate: str = None,
        enddate: str = None,
        diagnostic_name: str = "stratification",
        vert_coord: str = DEFAULT_OCEAN_VERT_COORD,
        loglevel: str = "WARNING",
    ):
        """Initialize the Stratification diagnostic.

        Args:
            catalog (str, optional): Path to the data catalog.
            model (str, optional): Name of the climate model to analyze.
            exp (str, optional): Experiment name.
            source (str, optional): Data source identifier.
            regrid (str, optional): Regridding method or target grid.
            startdate (str, optional): Start date of the analysis period (format: 'YYYY-MM-DD').
            enddate (str, optional): End date of the analysis period (format: 'YYYY-MM-DD').
            diagnostic_name (str, optional): Name of the diagnostic. Defaults to "stratification".
            vert_coord (str, optional): Vertical coordinate name. Defaults to DEFAULT_OCEAN_VERT_COORD.
            loglevel (str, optional): Logging level. Defaults to "WARNING".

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
        self.logger = log_configure(log_name="Stratification", log_level=loglevel)
        self.diagnostic_name = diagnostic_name
        if vert_coord is None:
            vert_coord = DEFAULT_OCEAN_VERT_COORD
        self.vert_coord = vert_coord
        self.processed_data = {}

    def run(
        self,
        outputdir: str = ".",
        overwrite: bool = True,
        region: str = None,
        regions: str | list = None,
        var: list = ["thetao", "so"],
        dim_mean=None,
        climatology: str | list = "month",
        reader_kwargs: dict = {},
        mld: bool = False,
        save_netcdf: bool = True,
    ):
        """Run the stratification diagnostic workflow.

        Retrieves data once, averages each region year by year, then computes
        density (and MLD), the temporal std, and the climatology on that field.

        Args:
            outputdir (str, optional): Directory where the output NetCDF file will be saved.
                Defaults to the current directory (".").
            overwrite (bool, optional): If True, overwrite the existing output file. Defaults to True.
            region (str, optional): Single region. Used when ``regions`` is not passed.
            regions (str, list, or None, optional): Region(s) for area selection. None means global
                evaluation. A list is processed with a single retrieve. Paired 1:1 with ``climatology``.
            var (list of str, optional): Names of variables to retrieve. Defaults to ["thetao", "so"].
            dim_mean (list of str or str, optional): Dimensions over which to average the data.
                If None, no averaging is applied.
            climatology (str or list, optional): Climatology period(s) (e.g. "DJF", "January"; see
                compute_climatology for all accepted values). A list must match ``regions`` in length.
                Defaults to "month".
            reader_kwargs (dict, optional): Additional keyword arguments passed to the data reader.
            mld (bool, optional): If True, compute mixed layer depth (MLD) and include it in the output.
            save_netcdf (bool, optional): Whether to save the processed data as netCDF files. Defaults to True.

        Raises:
            ValueError: If ``regions`` and ``climatology`` have different lengths, or if a
                climatology is not accepted by compute_climatology.

        """
        if regions is None:
            regions = region
        self.logger.info("Starting stratification diagnostic run.")
        super().retrieve(var=var, reader_kwargs=reader_kwargs, months_required=self.MINIMUM_MONTHS_REQUIRED)
        if "lev" in self.data.dims:
            self.data = self.data.rename({"lev": self.vert_coord})
        if self.data[self.vert_coord].attrs["units"] == "NEMO model layers":
            self.data[self.vert_coord].attrs["units"] = "m"
        super()._check_data(data=self.data[self.vert_coord], var=self.vert_coord, units="m")

        self.data.attrs["startdate"] = f"{self.data.time[0].values.astype('datetime64[D]')}"
        self.data.attrs["enddate"] = f"{self.data.time[-1].values.astype('datetime64[D]')}"

        pairs = self._region_climatology_pairs(regions=regions, climatology=climatology)

        self.processed_data = {}
        self.logger.debug(
            "Variables retrieved: %s, (region, climatology) pairs: %s, dim_mean: %s",
            var,
            pairs,
            dim_mean,
        )

        data_whole_region = self.data
        regions_list = []
        for reg, _ in pairs:
            if reg not in regions_list:
                regions_list.append(reg)
        region_info = self._region_limits(regions_list)

        pair_data = {}
        month_list = list(calendar.month_name)[1:]
        season_list = ["DJF", "MAM", "JJA", "SON"]
        for reg, clim in pairs:
            data_for_mean = data_whole_region
            if clim in season_list:
                data_for_mean = data_whole_region.sel(time=data_whole_region.time.dt.season == clim)
            elif clim in month_list:
                data_for_mean = data_whole_region.sel(time=data_whole_region.time.dt.month == month_list.index(clim) + 1)
            if dim_mean:
                pair_data[(reg, clim)] = data_for_mean
            else:
                pair_data[(reg, clim)] = super().select_region(data=data_for_mean, region=reg, drop=True)["data"]

        region_series = self._fldmean_regions_by_year(
            pair_data=pair_data,
            pairs=pairs,
            region_info=region_info,
            dim_mean=dim_mean,
        )

        for reg, clim in pairs:
            info = region_info[reg]
            self.region = info["region_name"]
            self.lat_limits = info["lat_limits"]
            self.lon_limits = info["lon_limits"]
            self.logger.info(
                "Processing region: %s, climatology: %s for diagnostic '%s'.",
                self.region,
                clim,
                self.diagnostic_name,
            )
            self.data = region_series[(reg, clim)].copy()
            self.logger.info("Computing stratification.")
            self.compute_stratification()
            if mld:
                self.logger.info("Computing mixed layer depth (MLD).")
                self.compute_mld()
                std_data = None
            else:
                std_data = self.compute_uncertainty(climatology=clim)
            self.compute_climatology(climatology=clim)
            if std_data is not None:
                self.data = self.data.merge(std_data)
            self.data.attrs["AQUA_region"] = self.region
            self.processed_data[(reg, clim)] = self.data
            if save_netcdf:
                product = "mld" if mld else "stratification"
                # MLD is saved as a Dataset too, so that the file keeps the dataset attributes
                # (region, climatology, dates) read by the plots and by the date check of load.
                data_to_save = self.data[["mld"]] if mld else self.data
                self.save_netcdf(
                    data_to_save,
                    diagnostic_product=product,
                    outputdir=outputdir,
                    overwrite=overwrite,
                    region=self.region,
                    climatology=clim,
                )
                self.logger.info("%s diagnostic saved to netCDF file.", product)

    def load(
        self,
        outputdir: str = ".",
        regions: str | list = None,
        climatology: str | list = "month",
        mld: bool = False,
        reader_kwargs: dict = {},
    ):
        """Populate the processed data from the netCDF files written by a previous run.

        Args:
            outputdir (str, optional): Directory where the data was saved. Defaults to ".".
            regions (str, list, or None, optional): Region(s) given to run. None means global evaluation.
            climatology (str or list, optional): Climatology period(s) given to run, paired 1:1 with
                ``regions``. Defaults to "month", as in run.
            mld (bool, optional): If True, load the MLD product instead of the stratification one.
            reader_kwargs (dict, optional): The Reader keyword arguments of the run, to match its realization.

        Raises:
            ValueError: If ``regions`` and ``climatology`` have different lengths.

        """
        self.realization = reader_kwargs.get("realization", DEFAULT_REALIZATION)
        product = "mld" if mld else "stratification"

        for reg, clim in self._region_climatology_pairs(regions=regions, climatology=climatology):
            # run names the files after the region long name, which is resolved here without any data access
            region_name = self._set_region(region=reg)[0] if reg is not None else "global"
            data = self.load_netcdf(
                diagnostic=self.diagnostic_name,
                diagnostic_product=product,
                outputdir=outputdir,
                # Same keys as save_netcdf, otherwise the file is not found
                extra_keys={"climatology": clim, "region": region_name},
                startdate=self.startdate,
                enddate=self.enddate,
            )
            if data is not None:
                self.processed_data[(reg, clim)] = data

    def _region_climatology_pairs(self, regions: str | list = None, climatology: str | list = None):
        """Pair the regions with their climatologies, 1:1.

        Args:
            regions (str, list, or None, optional): Region(s). None means global evaluation.
            climatology (str, list, or None, optional): Climatology period(s). None means "month".

        Returns:
            list: The (region, climatology) pairs, which are also the keys of processed_data.

        Raises:
            ValueError: If ``regions`` and ``climatology`` have different lengths.

        """
        regions_list = to_list(regions)
        if not regions_list:
            regions_list = [None]
        clim_list = to_list(climatology)
        if not clim_list:
            clim_list = ["month"]
        if len(clim_list) != len(regions_list):
            raise ValueError(
                f"regions ({len(regions_list)}) and climatology ({len(clim_list)}) must have the same length (paired 1:1)"
            )
        return list(zip(regions_list, clim_list))

    def _region_limits(self, regions_list: list) -> dict:
        """Look up each region's name, limits, and mask once."""
        info = {}
        for reg in regions_list:
            long_name, lon_limits, lat_limits = self._set_region(region=reg)
            region_object, region_sel, frac_threshold = self._resolve_regionmask_object(region=reg)
            info[reg] = {
                "region_name": long_name if long_name is not None else "global",
                "lon_limits": lon_limits,
                "lat_limits": lat_limits,
                "region_object": region_object,
                "region_sel": region_sel,
                "frac_threshold": frac_threshold,
            }
        return info

    def _fldmean_regions_by_year(self, pair_data: dict, pairs: list, region_info: dict, dim_mean) -> dict:
        """Average every pair over one year at a time, in a single scheduler pass.

        Each pair already holds only the months needed by its climatology.
        The year slice stays lazy. All pair means share one ``dask.compute`` so
        each chunk is read once and discarded after the reductions. Concatenating
        the yearly means rebuilds the full time series without holding a year.
        """
        means = {pair: [] for pair in pairs}
        years = sorted({int(year) for pair in pairs for year in pair_data[pair].time.dt.year.values})
        for year in years:
            self.logger.info("Computing year %s", year)
            lazy_means = []
            year_pairs = []
            for reg, clim in pairs:
                data = pair_data[(reg, clim)]
                block = data.isel(time=(data.time.dt.year == year).values)
                if block.sizes.get("time", 0) == 0:
                    continue
                year_pairs.append((reg, clim))
                if dim_mean:
                    info = region_info[reg]
                    self.logger.debug(
                        "Computing fldmean over %s for region %s, year %s",
                        dim_mean,
                        info["region_name"],
                        year,
                    )
                    lazy_means.append(
                        self.reader.fldmean(
                            data=block,
                            dims=dim_mean,
                            lat_limits=info["lat_limits"],
                            lon_limits=info["lon_limits"],
                            region=info["region_object"],
                            region_sel=info["region_sel"],
                            frac_threshold=info["frac_threshold"],
                        )
                    )
                else:
                    lazy_means.append(block)
            if not lazy_means:
                continue
            computed = dask.compute(*lazy_means)
            for pair, result in zip(year_pairs, computed):
                means[pair].append(result)
        return {pair: xr.concat(parts, dim="time") for pair, parts in means.items()}

    def compute_stratification(self):
        """Compute the stratification by calculating the potential density.

        Adds 'rho' to the internal dataset; the climatology is computed later, in run().

        """
        self.logger.debug("Starting computation of potential density.")
        self.calculate_rho()
        self.logger.debug("Stratification computation completed successfully.")

    def compute_climatology(self, climatology: str = "season"):
        """Compute climatology for the dataset based on the specified period type.

        Every accepted value reduces the time axis, so that run() never loads the
        unreduced field into memory.

        Args:
            climatology (str, optional): Type of climatology to compute. Defaults to "season".
                Expected values:

                - A month name (e.g. "January"): mean of that month.
                - A season (e.g. "DJF"): mean of that season.
                - "month": monthly climatology, the 12 months kept along time.
                - "season": seasonal climatology, the 4 seasons kept along time.
                - "year": yearly means, one per year along time.
                - "total": mean over all available time steps.

        Raises:
            ValueError: If ``climatology`` is none of the values above.

        """
        self.logger.debug(f"Computing {climatology} climatology.")
        month_list = list(calendar.month_name)[1:]
        season_list = ["DJF", "MAM", "JJA", "SON"]
        if climatology in season_list:
            self.data = self.data.sel(time=self.data.time.dt.season == climatology).mean("time")
            self.data = self.data.assign_coords(time=climatology)
        elif climatology in month_list or climatology == "month":
            self.data = self.data.groupby("time.month").mean("time").rename({"month": "time"})
            self.data = self.data.assign_coords(time=[calendar.month_name[m] for m in self.data["time"].values])
            if climatology in month_list:
                self.data = self.data.sel(time=climatology)
        elif climatology in ["season", "year"]:
            self.data = self.data.groupby(f"time.{climatology}").mean("time").rename({climatology: "time"})
        elif climatology == "total":
            self.data = self.data.mean("time", keep_attrs=True)
        else:
            raise ValueError(
                f"Unknown climatology '{climatology}': expected a month name, one of {season_list}, "
                "'month', 'season', 'year' or 'total'."
            )
        self.data.attrs["AQUA_stratification_climatology"] = climatology
        self.logger.debug(f"{climatology.upper()} climatology computed successfully.")

    def compute_uncertainty(self, climatology: str = "season"):
        """Compute temporal std of thetao, so, and rho on the same months as the climatology.

        Must run before compute_climatology, while the monthly series is still present.

        Args:
            climatology (str, optional): Same period type as compute_climatology. Defaults to "season".

        Returns:
            xarray.Dataset: ``thetao_std``, ``so_std``, and ``rho_std`` with the climatology time axis.

        Raises:
            ValueError: If ``climatology`` is none of the values accepted by compute_climatology.

        """
        self.logger.debug(f"Computing {climatology} uncertainty.")
        month_list = list(calendar.month_name)[1:]
        season_list = ["DJF", "MAM", "JJA", "SON"]
        data = self.data[["thetao", "so", "rho"]]
        if climatology in season_list:
            std = data.sel(time=data.time.dt.season == climatology).std("time")
            std = std.assign_coords(time=climatology)
        elif climatology in month_list or climatology == "month":
            std = data.groupby("time.month").std("time").rename({"month": "time"})
            std = std.assign_coords(time=[calendar.month_name[m] for m in std["time"].values])
            if climatology in month_list:
                std = std.sel(time=climatology)
        elif climatology in ["season", "year"]:
            std = data.groupby(f"time.{climatology}").std("time").rename({climatology: "time"})
        elif climatology == "total":
            std = data.std("time", keep_attrs=True)
        else:
            raise ValueError(
                f"Unknown climatology '{climatology}': expected a month name, one of {season_list}, "
                "'month', 'season', 'year' or 'total'."
            )
        std_data = xr.Dataset()
        for var in ["thetao", "so", "rho"]:
            std_data[f"{var}_std"] = std[var]
            std_data[f"{var}_std"].attrs["units"] = data[var].attrs.get("units", "")
            std_data[f"{var}_std"].attrs["long_name"] = f"Temporal standard deviation of {var}"
        self.logger.debug(f"{climatology.upper()} uncertainty computed successfully.")
        return std_data

    @staticmethod
    def _rho_numpy(so, thetao):
        abs_so = convert_so(so)
        cons_thetao = convert_thetao(abs_so, thetao)
        # Potential density at 0 dbar minus 1000 kg/m^3 (units stay kg/m^3)
        return compute_rho(abs_so, cons_thetao, 0) - 1000

    def calculate_rho(self):
        data_thetao = super()._check_data(data=self.data["thetao"], var="thetao", units="degreeC")
        rho = xr.apply_ufunc(
            self._rho_numpy,
            self.data["so"],
            data_thetao,
            dask="parallelized",
            output_dtypes=[data_thetao.dtype],
        )
        self.data["rho"] = rho
        self.data["rho"].attrs["long_name"] = "Potential Density Anomaly"
        self.data["rho"].attrs["units"] = "kg/m^3"
        self.data["rho"].attrs["standard_name"] = "sea_water_sigma_theta"
        self.logger.debug("Potential density anomaly computed successfully.")

    def compute_mld(self):
        """Compute the mixed layer depth (MLD) from the density field.

        Uses the potential density anomaly ('rho') in the dataset to compute MLD and adds it as 'mld'.

        """
        self.logger.debug("Computing mixed layer depth (MLD) from density.")
        mld = compute_mld_cont(self.data[["rho"]], vert_coord=self.vert_coord, loglevel=self.loglevel)
        self.data["mld"] = mld["mld"]
        self.logger.debug("Added 'mld' (mixed layer depth) to dataset.")

    def save_netcdf(
        self,
        data,
        diagnostic: str = "ocean_circulation",
        diagnostic_product: str = "stratification",
        region: str = None,
        climatology: str = None,
        outputdir: str = ".",
        overwrite: bool = True,
    ):
        """Save the diagnostic output to a NetCDF file.

        Args:
            data (xarray.Dataset or xarray.DataArray): The dataset or data array to save.
            diagnostic (str, optional): High-level diagnostic category. Defaults to "ocean_circulation".
            diagnostic_product (str, optional): Specific diagnostic product name. Defaults to "stratification".
            region (str, optional): Region name to include in metadata or filename.
            climatology (str, optional): Climatology period to include in metadata or filename.
            outputdir (str, optional): Directory where the NetCDF file will be saved.
                Defaults to the current directory.
            overwrite (bool, optional): If True, force overwrite of NetCDF file even if it exists. Defaults to True.

        Returns:
            str: Path of the NetCDF file.

        """
        self.logger.info(
            f"Saving results to netCDF: diagnostic={diagnostic}, product={diagnostic_product}, "
            f"outputdir={outputdir}, region={region}, climatology={climatology}"
        )
        filepath = super().save_netcdf(
            data=data,
            diagnostic=self.diagnostic_name,
            diagnostic_product=diagnostic_product,
            outputdir=outputdir,
            overwrite=overwrite,
            # The same region can be paired with more than one climatology, which then has to be part of
            # the filename. It comes first, as the season and the frequency do in the other diagnostics.
            # load builds the same keys.
            extra_keys={"climatology": climatology, "region": region},
        )
        self.logger.info("NetCDF file saved successfully.")
        return filepath
