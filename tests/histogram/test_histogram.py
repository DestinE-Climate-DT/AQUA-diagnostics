import pytest
import xarray as xr

from aqua.core.exceptions import NoDataError
from aqua.diagnostics.histogram import Histogram

loglevel = "DEBUG"
MODEL = dict(model="IFS", exp="test-tco79", source="teleconnections")


@pytest.mark.diagnostics
class TestHistogram:
    """Tests for the Histogram diagnostic class."""

    def setup_method(self):
        self.hist = Histogram(**MODEL, startdate="1990-01-01", enddate="1991-12-31", bins=50, loglevel=loglevel)

    @pytest.mark.parametrize("density,units", [(True, None), (False, "counts")])
    def test_compute_propagates_metadata(self, density, units):
        """retrieve+compute_histogram yields valid hist data with AQUA_* attrs propagated."""
        self.hist.retrieve(var="skt")
        self.hist.compute_histogram(density=density)

        h = self.hist.histogram_data
        assert "center_of_bin" in h.dims and len(h.center_of_bin) == self.hist.bins
        assert h.attrs["AQUA_model"] == "IFS" and h.attrs["AQUA_exp"] == "test-tco79"
        assert h.attrs["AQUA_startdate"] == "1990-01-01" and h.attrs["AQUA_enddate"] == "1991-12-31"
        assert "AQUA_catalog" in h.attrs and "units" in h.center_of_bin.attrs
        if units:
            assert h.attrs["units"] == units

    def test_auto_dates_clean(self):
        """Auto-detected dates are clean YYYY-MM-DD (no timestamp 'T')."""
        hist = Histogram(**MODEL, bins=40, loglevel=loglevel)
        hist.retrieve(var="skt")
        hist.compute_histogram()
        assert "T" not in hist.histogram_data.attrs["AQUA_startdate"]
        assert "T" not in hist.histogram_data.attrs["AQUA_enddate"]

    def test_region_and_custom_range(self, tmp_path):
        """Named region resolves to limits, custom range constrains bin edges, nothing is written without save_netcdf."""
        hist = Histogram(**MODEL, region="tropics", bins=25, range=(250, 320), loglevel=loglevel)
        hist.run(var="skt", outputdir=tmp_path, save_netcdf=False)
        assert not list(tmp_path.rglob("*.nc"))

        assert hist.region == "Tropics"
        assert hist.lat_limits == [-15, 15]
        bins = hist.histogram_data.center_of_bin
        assert float(bins.min()) >= 250 and float(bins.max()) <= 320

    def test_full_run_with_formula(self, tmp_path):
        """End-to-end run with formula evaluation writes netCDF."""
        self.hist.run(
            var="skt+273.15",
            formula=True,
            long_name="Temperature",
            units="K",
            standard_name="temperature",
            outputdir=str(tmp_path),
            overwrite=True,
        )
        assert self.hist.data.attrs["units"] == "K"
        assert len(list(tmp_path.rglob("*.nc"))) > 0
        # Saving keeps the result in memory, so that the plots do not compute it again
        assert self.hist.histogram_data.chunks is None

    # "io" resolves to "Indian Ocean", whose space the filename drops
    @pytest.mark.parametrize("region, standard_name", [(None, None), ("io", "skin_temperature")])
    def test_save_load_round_trip(self, tmp_path, region, standard_name, caplog):
        """A fresh instance that never retrieved anything gets back the saved histogram (plot-only runs)."""
        dates = {"startdate": "1990-01-01", "enddate": "1991-12-31"}
        hist = Histogram(**MODEL, **dates, region=region, bins=50, loglevel=loglevel)
        hist.run(var="skt", standard_name=standard_name, outputdir=tmp_path)

        fresh = Histogram(**MODEL, **dates, region=region, loglevel=loglevel)
        fresh.load(var="skt", standard_name=standard_name, outputdir=tmp_path)
        xr.testing.assert_allclose(fresh.histogram_data, hist.histogram_data)

        # A histogram computed over another period is not loaded
        other = Histogram(**MODEL, startdate="1991-01-01", enddate="1991-12-31", region=region, loglevel=loglevel)
        other.load(var="skt", standard_name=standard_name, outputdir=tmp_path, expect_netcdf=True)
        assert other.histogram_data is None
        assert "ERROR" in [record.levelname for record in caplog.records]

        # As in the CLI with overwrite=False: the existing file is kept and loaded back over a rerun of the same period...
        rerun = Histogram(**MODEL, **dates, region=region, bins=10, loglevel=loglevel)
        rerun.run(var="skt", standard_name=standard_name, outputdir=tmp_path, overwrite=False)
        rerun.load(var="skt", standard_name=standard_name, outputdir=tmp_path)
        xr.testing.assert_allclose(rerun.histogram_data, hist.histogram_data)
        # ...but not over another period: run sets the dates of the data even when none are given
        undated = Histogram(**MODEL, region=region, bins=10, loglevel=loglevel)
        undated.run(var="skt", standard_name=standard_name, outputdir=tmp_path, overwrite=False)
        undated.load(var="skt", standard_name=standard_name, outputdir=tmp_path)
        assert undated.histogram_data.sizes["center_of_bin"] == 10

    def test_invalid_variable_raises(self):
        with pytest.raises(NoDataError, match="nonexistent_var"):
            self.hist.retrieve(var="nonexistent_var")

    def test_save_without_data_is_noop(self, tmp_path):
        """save_netcdf is a silent no-op when no histogram computed."""
        self.hist.save_netcdf(outputdir=str(tmp_path))
        assert self.hist.histogram_data is None
        assert list(tmp_path.rglob("*.nc")) == []
