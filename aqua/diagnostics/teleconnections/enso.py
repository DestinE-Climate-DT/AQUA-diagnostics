from aqua.core.exceptions import NotEnoughDataError
from aqua.core.logger import log_configure
from aqua.core.util import time_to_string
from aqua.core.util.sci_util import lon_to_360

from .base import BaseMixin


class ENSO(BaseMixin):
    """
    Class for calculating the El Niño Southern Oscillation (ENSO) index.
    This class is used to calculate the ENSO index from a given dataset.
    It inherits from the BaseMixin class and implements the necessary methods
    to calculate the ENSO index.
    """

    MINIMUM_MONTHS_REQUIRED = 24

    def __init__(
        self,
        catalog: str = None,
        model: str = None,
        exp: str = None,
        source: str = None,
        regrid: str = None,
        startdate: str = None,
        enddate: str = None,
        var: str = None,
        configdir: str = None,
        definition: str = "teleconnections-destine",
        loglevel: str = "WARNING",
    ):
        """
        Initialize the ENSO class.

        Args:
            catalog (str): Catalog name.
            model (str): Model name.
            exp (str): Experiment name.
            source (str): Source name.
            regrid (str): Regrid target. Default is None.
            startdate (str): Start date for data retrieval. Default is None.
            enddate (str): End date for data retrieval. Default is None.
            var (str): Variable to be used. If None, the variable will be determined by the definition.
            configdir (str): The directory where the definition file is located.
                             If None, the default directory will be used.
            definition (str): The filename of the definition file. Default is 'teleconnections-destine'.
            loglevel (str): Logging level. Default is 'WARNING'.
        """
        super().__init__(
            telecname="ENSO",
            catalog=catalog,
            model=model,
            exp=exp,
            source=source,
            regrid=regrid,
            startdate=startdate,
            enddate=enddate,
            var=var,
            configdir=configdir,
            definition=definition,
            loglevel=loglevel,
        )
        self.logger = log_configure(log_name="ENSO", log_level=loglevel)

    def retrieve(self, reader_kwargs: dict = {}) -> None:
        """Retrieve the data for the ENSO index.

        Args:
            reader_kwargs (dict): Additional keyword arguments for the Reader.
                                  Default is an empty dictionary.
        """
        # Assign self.data, self.reader, self.catalog
        super().retrieve(var=self.var, reader_kwargs=reader_kwargs, months_required=self.MINIMUM_MONTHS_REQUIRED)

        self.data = self.reader.timmean(self.data, freq="MS")

    def compute_index(self, months_window: int = 3, box_brd: bool = True, overwrite: bool = False):
        """ "
        Evaluate station based index for a teleconnection.
        Field data must be monthly gridded data.

        Args:
            months_window (int, opt): months for rolling average, default is 3
            box_brd (bool, opt): choose if coordinates are comprised or not.
                                 Default is True
            overwrite (bool, opt): if True, the index is recalculated, default is False
        """

        if self.index is not None and not overwrite:
            self.logger.info("ENSO index already calculated, skipping.")
            return
        if self.data is None:
            raise NotEnoughDataError("Data not retrieved")

        latN = self.definition.get("latN")  # noqa: N806
        latS = self.definition.get("latS")  # noqa: N806
        lonW = self.definition.get("lonW")  # noqa: N806
        lonE = self.definition.get("lonE")  # noqa: N806

        if self.data[self.var].lon.min() >= 0:
            lonW = lon_to_360(lonW)  # noqa: N806
            lonE = lon_to_360(lonE)  # noqa: N806

        self.logger.debug(f"lonW: {lonW}, lonE: {lonE}")
        self.logger.debug(f"latN: {latN}, latS: {latS}")

        data = self.reader.fldmean(self.data[self.var], lon_limits=[lonW, lonE], lat_limits=[latS, latN], box_brd=box_brd)

        # For the groupby operation it is better to load the data in memory
        data.load()

        data_an = data.groupby("time.month") - data.groupby("time.month").mean(dim="time")
        field_mean_an = data_an.rolling(time=months_window, center=True).mean(skipna=True)
        field_mean_an = field_mean_an.rename("index")
        field_mean_an.attrs["long_name"] = "Niño 3.4 index"

        self.logger.debug("Index evaluated")

        field_mean_an.attrs["AQUA_startdate"] = time_to_string(self.startdate)
        field_mean_an.attrs["AQUA_enddate"] = time_to_string(self.enddate)

        self.index = field_mean_an
