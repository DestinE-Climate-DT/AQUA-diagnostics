from aqua.core.exceptions import NotEnoughDataError
from aqua.core.logger import log_configure
from aqua.diagnostics.base import Diagnostic


class VariabilityMap(Diagnostic):
    """
    Variability Map Computation

    Note: Variability means STD in this diagnostic
    """

    # The STD along time needs at least two time steps to be defined, whatever the frequency of the data
    MINIMUM_TIMESTEPS_REQUIRED = 2

    def __init__(
        self,
        catalog: str = None,
        model: str = None,
        exp: str = None,
        source: str = None,
        startdate: str = None,
        enddate: str = None,
        region: str = None,
        regrid: str = None,
        var: str = None,
        long_name: str = None,
        short_name: str = None,
        units: str = None,
        anomalies: bool = False,
        detrend: bool = False,
        reader_kwargs: dict = None,
        diagnostic_name: str = "variability_map",
        loglevel: str = "WARNING",
    ):
        """
        Initialize the 'VariabilityMap' class.

        This class is designed to load an xarray.Dataset and computes STD.

        Args:
            catalog (str): catalog. If None, determined by the Reader.
            model (str): Name of the data
            exp (str): Name of the experiment
            source (str): the source.
            startdate (str): Start date. If None, all available data is used.
            enddate  (str): End date. If None, all available data is used.
            region (str): Region to select, by its name in the regions file. Default is None, for the global map.
            regrid (str): Regrid option for the data. NOTE: the regridding will be applied before computing the STD.
            var (str): Variable name from data. Default is 'None'.
            long_name (str): If not given extracted from the data.
            short_name (str): If not given extracted from the data.
            units (str): If given, the data is converted to these units.
            anomalies (bool): If True, the STD is computed on the anomalies with respect to the monthly climatology
                of the period, i.e. without the seasonal cycle. Every calendar month must then be present at least twice.
                Default is False.
            detrend (bool): If True, the linear trend is removed before computing the STD. Default is False.
            reader_kwargs (dict, optional): Additional keyword arguments for the Reader (e.g. fix, realization).
            diagnostic_name (str): Name used for the output files, usually the collection name.
                Default is 'variability_map'.
            loglevel (str): Default WARNING.
        """
        super().__init__(
            catalog=catalog,
            model=model,
            exp=exp,
            source=source,
            startdate=startdate,
            enddate=enddate,
            regrid=regrid,
            loglevel=loglevel,
        )
        self.logger = log_configure(log_level=loglevel, log_name="VariabilityMap")
        self.diagnostic_name = diagnostic_name
        self.region = region
        self.region_longname = None

        self.var = var
        self.long_name = long_name
        self.short_name = short_name
        self.units = units
        self.anomalies = anomalies
        self.detrend = detrend
        self.reader_kwargs = reader_kwargs or {}

        # To be assigned after STD computation in run()
        self.data_std = None

    def retrieve(self):
        """
        Retrieve the data for the given variable as a DataArray, with units and names set, on the region if given.

        Raises:
            NotEnoughDataError: If fewer than MINIMUM_TIMESTEPS_REQUIRED time steps are available.
        """
        super().retrieve(var=self.var, reader_kwargs=self.reader_kwargs)
        self.data = self.data[self.var]
        # The dates are on the Dataset only, and the realization is not set by the Reader
        self._set_date_attrs()
        self.data.attrs["AQUA_realization"] = self.realization
        if self.data.sizes["time"] < self.MINIMUM_TIMESTEPS_REQUIRED:
            raise NotEnoughDataError(
                f"Not enough data for {self.model} {self.exp} {self.source}: at least "
                f"{self.MINIMUM_TIMESTEPS_REQUIRED} time steps required, only {self.data.sizes['time']} found."
            )

        if self.units is not None:
            self.data = self._check_data(data=self.data, var=self.var, units=self.units)
        else:
            self.units = self.data.attrs.get("units")
        # long_name is always defined for the plot title and description
        self.data.attrs["long_name"] = self.long_name or self.data.attrs.get("long_name", self.var)
        # short_name is used as the name of the variable in plots and filenames
        self.data.attrs["short_name"] = self.short_name or self.var
        self.data.name = self.data.attrs["short_name"]
        if self.region is not None:
            selection = self.select_region(self.data, region=self.region)
            self.data, self.region_longname = selection["data"], selection["region"]

    def run(self, outputdir: str = "./", overwrite: bool = True, save_netcdf: bool = True):
        """
        Retrieve the data (regridded if requested), compute the STD along time and optionally save it.

        Args:
            outputdir (str): output directory. Default is './'.
            overwrite (bool): If True, overwrite an existing netcdf. Default is True.
            save_netcdf (bool): If True, save the STD map as netcdf. Default is True.
        """
        self.retrieve()
        self.compute_std()
        self.logger.info("Variability Map computation complete")
        # The time series is no longer needed, release it
        self.data = None

        if save_netcdf:
            self.save_netcdf(outputdir=outputdir, overwrite=overwrite)

    def compute_std(self):
        """
        Compute the STD along time of the retrieved data, or of their anomalies and detrended if requested.

        The STD is computed once over the whole period at every grid point: the netcdf and the plots reuse it.
        With anomalies or detrend, the map has the attribute ``AQUA_preprocessing`` ('anomalies', 'detrended'
        or 'detrended_anomalies'), used in the titles and filenames.

        Raises:
            NotEnoughDataError: If the anomalies are requested and a calendar month is present only once.
        """
        data = self.data
        if self.anomalies:
            # A calendar month present only once would have zero anomalies, hence a zero STD
            if int(data["time"].groupby("time.month").count().min()) < 2:
                raise NotEnoughDataError(
                    f"Not enough data for the anomalies of {self.model} {self.exp} {self.source}: "
                    "every calendar month must be present at least twice."
                )
            data = data.groupby("time.month") - data.groupby("time.month").mean("time")
        if self.detrend:
            # skipna: with Dask, the fit fails on the points with missing values (e.g. land)
            data = self.reader.detrend(data, dim="time", skipna=True)
        self.data_std = self.reader.timstd(data).load()

        preprocessing = "_".join(name for name, done in (("detrended", self.detrend), ("anomalies", self.anomalies)) if done)
        if preprocessing:
            self.data_std.attrs["AQUA_preprocessing"] = preprocessing

    def save_netcdf(self, outputdir: str = "./", overwrite: bool = True):
        """
        Save self.data_std to a netcdf file.

        Args:
            outputdir (str): output directory. Default is './'.
            overwrite (bool): If True, overwrite an existing file. Default is True.
        """
        extra_keys = {
            "var": self.data_std.name,
            # A region key even in the global case, to have a stable filename
            "region": self.region_longname.replace(" ", "").lower() if self.region_longname is not None else "global",
        }
        # The STD of the anomalies or of the detrended data must not overwrite the one of the data
        if "AQUA_preprocessing" in self.data_std.attrs:
            extra_keys["preprocessing"] = self.data_std.attrs["AQUA_preprocessing"]
        self.logger.info("Saving the variability map to netcdf in %s", outputdir)
        super().save_netcdf(
            data=self.data_std,
            diagnostic=self.diagnostic_name,
            diagnostic_product="variability_map",
            outputdir=outputdir,
            overwrite=overwrite,
            extra_keys=extra_keys,
        )
