from aqua.core.fixer import EvaluateFormula
from aqua.core.histogram import histogram
from aqua.core.logger import log_configure
from aqua.core.util import DEFAULT_REALIZATION
from aqua.diagnostics.base import Diagnostic


class Histogram(Diagnostic):
    """
    Class to compute histograms and probability density functions (PDFs) of a variable
    over a specified region. Retrieves data from catalog, computes histograms/PDFs
    for the entire period, and saves results to netcdf files.
    """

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
        region: str = None,
        lon_limits: list = None,
        lat_limits: list = None,
        regions_file_path: str = None,
        bins: int = 100,
        range: tuple = None,
        weighted: bool = True,
        diagnostic_name: str = "histogram",
        loglevel: str = "WARNING",
    ):
        """
        Initialize the Histogram diagnostic class.

        Args:
            model (str): Model to be used for data retrieval.
            exp (str): Experiment to be used for data retrieval.
            source (str): Source to be used for data retrieval.
            catalog (str, optional): Catalog for data retrieval.
            regrid (str, optional): Regridding method.
            startdate (str, optional): Start date of data to retrieve.
            enddate (str, optional): End date of data to retrieve.
            region (str, optional): Region for data retrieval.
            lon_limits (list, optional): Longitude limits of region.
            lat_limits (list, optional): Latitude limits of region.
            regions_file_path (str, optional): Path to regions file.
            bins (int, optional): Number of bins for histogram. Default 100.
            range (tuple, optional): Range for histogram bins (min, max).
            weighted (bool, optional): Use latitudinal weights. Default True.
            diagnostic_name (str, optional): Name of diagnostic. Default 'histogram'.
            loglevel (str, optional): Log level.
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

        self.diagnostic_name = diagnostic_name
        self.logger = log_configure(log_level=loglevel, log_name="Histogram")

        # Region setup using parent class method
        self.region, self.lon_limits, self.lat_limits = self._set_region(
            region=region,
            regions_file_path=regions_file_path,
            lon_limits=lon_limits,
            lat_limits=lat_limits,
        )
        self.region_object, self.region_sel, self.frac_threshold = self._resolve_regionmask_object(
            region=region, regions_file_path=regions_file_path
        )

        # Histogram parameters
        self.bins = bins
        self.range = range
        self.weighted = weighted

        # Results storage - only longterm histogram
        self.histogram_data = None

    def retrieve(
        self,
        var: str,
        formula: bool = False,
        long_name: str = None,
        units: str = None,
        standard_name: str = None,
        reader_kwargs: dict = {},
    ):
        """
        Retrieve data for the specified variable using the parent Diagnostic class.

        Args:
            var (str): Variable to retrieve.
            formula (bool): Whether to use formula for variable.
            long_name (str): Long name of variable.
            units (str): Units of variable.
            standard_name (str): Standard name of variable.
            reader_kwargs (dict): Additional Reader kwargs.
        """
        self.logger.info("Retrieving data for variable %s", var)

        if formula:
            # Call parent retrieve without var to get all variables needed for formula
            super().retrieve(reader_kwargs=reader_kwargs, months_required=self.MINIMUM_MONTHS_REQUIRED)
            self.logger.debug("Evaluating formula %s", var)
            self.data = EvaluateFormula(
                data=self.data, formula=var, long_name=long_name, short_name=standard_name, units=units, loglevel=self.loglevel
            ).evaluate()
            if self.data is None:
                raise ValueError(f"Error evaluating formula {var}")
        else:
            # Call parent retrieve with the specific variable
            super().retrieve(var=var, reader_kwargs=reader_kwargs, months_required=self.MINIMUM_MONTHS_REQUIRED)
            if self.data is None:
                raise ValueError(f"Variable {var} not found")
            self.data = self.data[var]

        # Re-apply AQUA_* attrs lost when restricting from Dataset to DataArray.
        self._set_date_attrs()
        self.data.attrs["AQUA_catalog"] = self.catalog
        self.data.attrs["AQUA_model"] = self.model
        self.data.attrs["AQUA_exp"] = self.exp
        self.data.attrs["AQUA_realization"] = self.realization
        if self.region is not None:
            self.data.attrs["AQUA_region"] = self.region

        # Customize data attributes
        if units is not None:
            self.data = self._check_data(data=self.data, var=var, units=units)
        if long_name is not None:
            self.data.attrs["long_name"] = long_name
        if standard_name is not None:
            self.data.attrs["standard_name"] = standard_name
            self.data.name = standard_name
        else:
            self.data.attrs["standard_name"] = var

    def compute_histogram(self, box_brd: bool = True, density: bool = True):
        """
        Compute histogram of the data for the entire period.

        Args:
            box_brd (bool): Include box boundaries in area selection.
            density (bool): If True, returns PDF normalized to integrate to 1.
        """
        self.logger.info("Computing histogram")

        # self.data is already sliced to [startdate, enddate] by the base class.
        data = self.data

        # Select region if specified
        if self.region_object is not None or self.lon_limits is not None or self.lat_limits is not None:
            data = self.reader.select_area(
                data,
                lon=self.lon_limits,
                lat=self.lat_limits,
                box_brd=box_brd,
                region=self.region_object,
                region_sel=self.region_sel,
                frac_threshold=self.frac_threshold,
            )

        # If range is not specified, compute it from the data
        hist_range = self.range
        if hist_range is None:
            self.logger.debug("Computing range from data")
            # Compute min and max from data (this will trigger computation if using dask)
            data_min = float(data.min().values)
            data_max = float(data.max().values)
            # Add small buffer to avoid edge effects
            buffer = (data_max - data_min) * 0.01
            hist_range = (data_min - buffer, data_max + buffer)
            self.logger.debug("Computed range: %s", hist_range)

        hist_data = histogram(
            data, bins=self.bins, range=hist_range, weighted=self.weighted, density=density, loglevel=self.loglevel
        )

        # Copy original variable metadata to center_of_bin for xlabel
        # (histogram() overrides hist_data.attrs["units"] with the PDF/count unit).
        if hasattr(data, "standard_name"):
            hist_data.center_of_bin.attrs["standard_name"] = data.standard_name
        if hasattr(data, "long_name"):
            hist_data.center_of_bin.attrs["long_name"] = data.long_name

        self.histogram_data = hist_data

    def save_netcdf(self, outputdir: str = "./", overwrite: bool = True):
        """
        Save histogram data to netcdf file.

        Args:
            outputdir (str): Output directory.
            overwrite (bool): Rebuild if file exists.
        """
        if self.histogram_data is None:
            self.logger.error("No histogram data available")
            return

        var = getattr(self.histogram_data, "standard_name", "unknown")
        # load builds the same keys
        extra_keys = {"var": var}
        if self.region is not None:
            extra_keys["region"] = self.region.replace(" ", "").lower()

        self.logger.info("Saving histogram for variable %s", var)
        super().save_netcdf(
            data=self.histogram_data,
            diagnostic=self.diagnostic_name,
            diagnostic_product="histogram",
            outputdir=outputdir,
            overwrite=overwrite,
            extra_keys=extra_keys,
        )

    def load(
        self,
        var: str,
        standard_name: str = None,
        outputdir: str = "./",
        reader_kwargs: dict = None,
        expect_netcdf: bool = False,
    ):
        """
        Populate the histogram from the netcdf file written by a previous run.

        A missing file leaves the result untouched, so that load can be called both before run,
        to keep a previous result, and after it, or alone to plot without recomputing anything.
        If startdate or enddate is set, a file computed over a different period is not loaded.

        Args:
            var (str): The variable that was computed.
            standard_name (str, optional): The standard name of the variable, if one was used to compute it.
            outputdir (str, optional): The directory where the data was saved. Default is './'.
            reader_kwargs (dict, optional): The Reader keyword arguments of the run, to match its realization.
            expect_netcdf (bool, optional): If True, a missing file is logged as an error instead of info. Defaults to False.
        """
        self.realization = (reader_kwargs or {}).get("realization", DEFAULT_REALIZATION)

        # Same keys as save_netcdf, otherwise the file is not found: the variable is named after
        # the standard_name that retrieve attached to the data
        extra_keys = {"var": standard_name if standard_name is not None else var}
        if self.region is not None:
            extra_keys["region"] = self.region.replace(" ", "").lower()

        data = self.load_netcdf(
            diagnostic=self.diagnostic_name,
            diagnostic_product="histogram",
            outputdir=outputdir,
            extra_keys=extra_keys,
            as_dataarray=True,
            startdate=self.startdate,
            enddate=self.enddate,
            expect_netcdf=expect_netcdf,
        )
        if data is not None:
            self.histogram_data = data

    def run(
        self,
        var: str,
        formula: bool = False,
        long_name: str = None,
        units: str = None,
        standard_name: str = None,
        box_brd: bool = True,
        density: bool = True,
        outputdir: str = "./",
        overwrite: bool = True,
        save_netcdf: bool = True,
        reader_kwargs: dict = {},
    ):
        """
        Run all steps for histogram computation.

        Args:
            var (str): Variable to retrieve and compute.
            formula (bool): Use formula for variable.
            long_name (str): Long name of variable.
            units (str): Units of variable.
            standard_name (str): Standard name of variable.
            box_brd (bool): Include box boundaries.
            density (bool): Return PDF (normalized) instead of counts.
            outputdir (str): Output directory.
            overwrite (bool): Rebuild existing files.
            save_netcdf (bool): Whether to save the histogram as a netcdf file. Default is True.
            reader_kwargs (dict): Additional Reader kwargs.
        """
        self.logger.info("Running Histogram diagnostic for %s", var)

        # Retrieve data
        self.retrieve(
            var=var,
            formula=formula,
            long_name=long_name,
            units=units,
            standard_name=standard_name,
            reader_kwargs=reader_kwargs,
        )

        # Compute histogram
        self.logger.info("Computing histogram")
        self.compute_histogram(box_brd=box_brd, density=density)

        if save_netcdf:
            self.logger.info("Saving histogram to netcdf")
            self.save_netcdf(outputdir=outputdir, overwrite=overwrite)

        self.logger.info("Histogram diagnostic computation completed")
