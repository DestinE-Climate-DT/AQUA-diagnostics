import pytest
import xarray as xr

from aqua.core.util import time_to_string
from aqua.diagnostics import SeaIce
from tests.shared_constants import APPROX_REL, LOGLEVEL

# pytest approximation, to bear with different machines
approx_rel = APPROX_REL * 10
abs_rel = 1e-4
loglevel = LOGLEVEL

catalog = "ci"
model = "FESOM"
exp = "hpz3"
source = "monthly-2d"

# pytestmark groups tests that run sequentially on the same worker to avoid conflicts
# These tests repeatedly call SeaIce.compute_seaice() which accesses shared data
pytestmark = [pytest.mark.diagnostics, pytest.mark.xdist_group(name="diagnostic_setup_class")]


class TestSeaIce:
    """Test the SeaIce class."""

    @pytest.mark.parametrize(
        ("method", "variable", "january", "arctic_std"),
        [
            ("extent", "siconc", [19.97700277, 2.73404562, 0.57494649], [4.46861178, 4.85537416]),
            ("volume", "sithick", [44.02792693, 1.60707774, 0.29407493], [8.91463271, 9.42530531]),
        ],
    )
    def test_regional_integrals_and_within_year_std(self, method, variable, january, arctic_std):
        """Check grid alignment across hemispheres and the Greenwich meridian against pre-refactor results."""
        regions = ["arctic", "antarctic", "weddell_sea_ice"]
        seaice = SeaIce(
            catalog=catalog,
            model=model,
            exp=exp,
            source=source,
            startdate="1991-01-01",
            enddate="1992-12-31",
            regions=regions,
            regrid="r100",
            loglevel=loglevel,
        )

        result, std = seaice.compute_seaice(method=method, var=variable, calc_std_freq="annual")

        xr.testing.assert_equal(result.time, seaice.data.time)
        for region, expected in zip(regions, january, strict=True):
            series = result[f"sea_ice_{method}_{region}"]
            assert series.isel(time=0).item() == pytest.approx(expected)
            assert series.attrs["AQUA_region"] == seaice.regions_definition[region]["longname"]
            assert series.attrs["AQUA_method"] == method
            assert series.attrs["AQUA_target_grid"] == "r100"
            assert "Area selection" in series.attrs["history"]

        assert std.year.to_numpy().tolist() == [1991, 1992]
        assert std[f"std_sea_ice_{method}_arctic"].to_numpy() == pytest.approx(arctic_std)

    @pytest.mark.parametrize(
        ("method", "region", "value", "expected_units", "variable", "calc_std_freq", "expect_exception", "error_message"),
        [
            # Valid cases without standard deviation
            ("extent", "arctic", 17.2719, "million km^2", "siconc", None, None, None),
            ("extent", "weddell_sea_ice", 4.5872, "million km^2", "siconc", None, None, None),
            ("volume", "arctic", 13.7552, "thousands km^3", "siconc", None, None, None),
            ("volume", "antarctic", 9.1140, "thousands km^3", "siconc", None, None, None),
            # Valid cases with standard deviation computation
            ("extent", "arctic", 3.9402, "million km^2", "siconc", "annual", None, None),
            ("extent", "antarctic", 0.7623, "million km^2", "siconc", "monthly", None, None),
            ("volume", "antarctic", 1.003, "thousands km^3", "siconc", "monthly", None, None),
            # Invalid cases (Errors expected)
            ("wrong_method", "antarctic", None, None, "siconc", None, ValueError, "Invalid method"),
            # ('extent',       'weddell_sea', None, None, 'errorvar', None, ValueError,   None),
            # ('volume',       'antarctic',   None, None, 'errorvar', None, ValueError,   None),
            # Invalid standard deviation cases
            # ('extent', 'weddell_sea', None, None, 'errorvar', None, ValueError, None),
            # ('volume', 'antarctic',   None, None, 'errorvar', None, ValueError, None)
        ],
    )
    def test_seaice_compute_with_std(
        self, method, region, value, expected_units, variable, calc_std_freq, expect_exception, error_message
    ):
        """Test sea ice computation including std for both valid and invalid cases."""

        seaice = SeaIce(
            catalog=catalog,
            model=model,
            exp=exp,
            source=source,
            startdate="1991-01-01",
            enddate="2000-01-01",
            regions=region,
            regrid="r100",
            loglevel=loglevel,
        )

        # Handle expected exceptions first
        if expect_exception:
            with pytest.raises(expect_exception, match=error_message if error_message else ""):
                seaice.compute_seaice(method=method, var=variable, calc_std_freq=calc_std_freq)
            return

        # Valid case: compute sea ice with or without standard deviation result is a Tuple if calc_std_freq is not None
        result = seaice.compute_seaice(method=method, var=variable, calc_std_freq=calc_std_freq)

        if calc_std_freq:
            assert isinstance(result, tuple)
            assert len(result) == 2

            # unpack the tuple
            res, res_std = result

            assert isinstance(res, xr.Dataset)
            assert isinstance(res_std, xr.Dataset)

            regionlower = region.lower().replace(" ", "_")
            var_name = f"sea_ice_{method}_{regionlower}"
            std_var_name = f"std_sea_ice_{method}_{regionlower}"

            assert all(c in ["variable", "time"] for c in res.coords)
            assert list(res.data_vars) == [var_name]
            assert res.attrs["units"] == expected_units

            # Adjusted assertion for time coordinate
            expected_time_coord = "year" if calc_std_freq == "annual" else "month" if calc_std_freq == "monthly" else "time"
            assert expected_time_coord in res_std.coords

            assert list(res_std.data_vars) == [std_var_name]
            assert res_std.attrs["units"] == expected_units  # Std should retain units

        else:
            # If no std computation, result should be a single Dataset
            assert isinstance(result, xr.Dataset)
            regionlower = region.lower().replace(" ", "_")
            var_name = f"sea_ice_{method}_{regionlower}"

            assert all(c in ["variable", "time"] for c in result.coords)
            assert list(result.data_vars) == [var_name]
            assert result.attrs["units"] == expected_units
            assert result[var_name].values[5] == pytest.approx(value, rel=approx_rel)

    @pytest.mark.parametrize(
        ("method", "region", "january_mean", "january_std", "std_period"),
        [
            ("extent", "arctic", 21.4141, 1.11066437, None),
            ("extent", "antarctic", 3.2294, 0.96213550, None),
            ("volume", "arctic", 45.22831527, 1.17218213, ("1993-01-01", "1994-12-31")),
        ],
    )
    def test_get_seasonal_cycle_with_region(self, method, region, january_mean, january_std, std_period):
        """Monthly spread uses the integrated series over the requested period, before averaging by month."""
        start = "1991-01-01"
        end = "1992-12-31" if std_period else "1994-12-31"
        std_start, std_end = std_period or (None, None)
        seaice = SeaIce(
            catalog=catalog,
            model=model,
            exp=exp,
            source=source,
            startdate=start,
            enddate=end,
            std_startdate=std_start,
            std_enddate=std_end,
            regions=region,
            regrid="r100",
            loglevel=loglevel,
        )

        result, result_std = seaice.compute_seaice(method=method, get_seasonal_cycle=True, calc_std_freq="monthly")

        assert isinstance(result, xr.Dataset)
        assert isinstance(result_std, xr.Dataset)
        cycle = result[f"sea_ice_{method}_{region}"]
        spread = result_std[f"std_sea_ice_{method}_{region}"]
        assert cycle.month.to_numpy().tolist() == list(range(1, 13))
        xr.testing.assert_equal(spread.month, cycle.month)
        assert cycle.sel(month=1).item() == pytest.approx(january_mean, rel=approx_rel)
        assert spread.sel(month=1).item() == pytest.approx(january_std, rel=approx_rel)
        assert cycle.attrs["AQUA_startdate"] == start[:7]
        assert cycle.attrs["AQUA_enddate"] == end[:7]
        assert spread.attrs["AQUA_std_startdate"] == (std_start or start)[:7]
        assert spread.attrs["AQUA_std_enddate"] == (std_end or end)[:7]
        assert "AQUA_startdate" not in spread.attrs
        assert "AQUA_enddate" not in spread.attrs

    @pytest.mark.parametrize(
        ("method", "region", "value", "variable", "expect_exception"),
        [
            # Valid cases without standard deviation
            ("fraction", "arctic", 0.2817, "siconc", None),
            ("thickness", "antarctic", 0.0619, "sithick", None),
            # Invalid cases (Errors expected)
            ("fraction", [1, 2, 3], None, "siconc", ValueError),
        ],
    )
    def test_seaice_2d_monthly_climatology(self, method, region, value, variable, expect_exception):
        """Check monthly mean maps and invalid region handling."""

        def create_seaice():
            return SeaIce(
                catalog=catalog,
                model=model,
                exp=exp,
                source=source,
                startdate="1991-01-01",
                enddate="2000-01-01",
                regions=region,
                regrid="r100",
                loglevel=loglevel,
            )

        # Handle expected exceptions first
        if expect_exception:
            with pytest.raises(expect_exception):
                seaice = create_seaice()
                seaice.compute_seaice(method=method, var=variable)
            return
        else:
            seaice = create_seaice()

        # Valid case: compute sea ice
        result = seaice.compute_seaice(method=method, var=variable)

        assert isinstance(result, xr.Dataset)

        # Get the specific variable from the dataset
        regionlower = region.lower().replace(" ", "_")
        var_name = f"sea_ice_{method}_{regionlower}"
        result_data = result[var_name]

        assert isinstance(result_data, xr.DataArray)

        meanres = result_data.mean(skipna=True).values

        assert meanres == pytest.approx(value, rel=approx_rel, abs=abs_rel)

    @pytest.mark.parametrize(
        ("method", "stat", "freq", "units", "dim", "labels", "arctic", "antarctic"),
        [
            ("fraction", "mean", "monthly", "1", "month", [3, 9], [0.34108, 0.19711], [0.01167, 0.14395]),
            ("thickness", "std", "annual", "m", "year", [1991, 1994], [0.16603, 0.18719], [0.03950, 0.04647]),
        ],
    )
    def test_seaice_2d_hemispheres(self, method, stat, freq, units, dim, labels, arctic, antarctic):
        """Selecting both hemispheres from one field keeps masks and metadata independent."""
        seaice = SeaIce(
            catalog=catalog,
            model=model,
            exp=exp,
            source=source,
            startdate="1991-01-01",
            enddate="1994-12-31",
            regions=["arctic", "antarctic"],
            regrid="r100",
            loglevel=loglevel,
        )
        result = seaice.compute_seaice(method=method, stat=stat, freq=freq)

        assert "AQUA_region" not in seaice.data[seaice.var].attrs
        for region, expected in [("arctic", arctic), ("antarctic", antarctic)]:
            field = result[f"sea_ice_{method}_{region}"]
            assert field.attrs["AQUA_region"] == region.capitalize()
            assert field.attrs["units"] == units
            assert f"sea ice {method} climatology" in field.attrs["history"]
            opposite = field.lat < 0 if region == "arctic" else field.lat > 0
            assert field.isel(lat=opposite).isnull().all()
            means = field.sel({dim: labels}).mean(("lat", "lon"))
            assert means.values == pytest.approx(expected, rel=approx_rel, abs=abs_rel)

    def test_seaice_std_uses_std_window_dates(self):
        """Std result metadata uses std_startdate/std_enddate when provided."""
        seaice = SeaIce(
            catalog=catalog,
            model=model,
            exp=exp,
            source=source,
            startdate="1991-01-01",
            enddate="2000-01-01",
            std_startdate="1994-01-01",
            std_enddate="1996-12-31",
            regions="arctic",
            regrid="r100",
            loglevel=loglevel,
        )

        _, result_std = seaice.compute_seaice(method="extent", var="siconc", calc_std_freq="annual")
        std_var_name = "std_sea_ice_extent_arctic"

        assert result_std[std_var_name].attrs["AQUA_std_startdate"] == time_to_string(seaice.std_startdate, format="%Y-%m")
        assert result_std[std_var_name].attrs["AQUA_std_enddate"] == time_to_string(seaice.std_enddate, format="%Y-%m")
        assert "AQUA_startdate" not in result_std[std_var_name].attrs
        assert "AQUA_enddate" not in result_std[std_var_name].attrs
