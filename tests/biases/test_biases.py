import os
from unittest.mock import MagicMock

import cartopy.crs as ccrs
import numpy as np
import pytest
import xarray as xr
from scipy import stats

from aqua.core.exceptions import NoDataError
from aqua.diagnostics import Climatology, PlotBias, PlotClimatology, StatBias
from tests.shared_constants import APPROX_REL, DPI, LOGLEVEL

# Tolerance for numerical comparisons
approx_rel = APPROX_REL
loglevel = LOGLEVEL

# pytestmark groups tests that run sequentially on the same worker to avoid conflicts
# These tests use setup_class with shared resources (data fetching, tmp files)
pytestmark = [pytest.mark.diagnostics, pytest.mark.xdist_group(name="diagnostic_setup_class")]


# Module-level fixtures
@pytest.fixture(scope="module")
def climatology_instance(tmp_path_factory):
    """Create a Climatology instance with pre-fetched data."""
    outputdir = str(tmp_path_factory.mktemp("output"))
    gb = Climatology(
        catalog="ci",
        model="ERA5",
        exp="era5-hpz3",
        source="monthly",
        regrid="r100",
        outputdir=outputdir,
    )
    gb.retrieve()
    return gb


@pytest.fixture(scope="module")
def plot_climatology_instance(climatology_instance):
    """Create a PlotClimatology instance."""
    return PlotClimatology(dpi=DPI, outputdir=climatology_instance.outputdir)


@pytest.fixture(scope="module")
def plot_biases_instance(climatology_instance):
    """Create a PlotBias instance."""
    return PlotBias(dpi=DPI, outputdir=climatology_instance.outputdir)


@pytest.fixture
def test_var():
    """Variable to test with."""
    return "q"


class TestBiases:
    """Test suite for Biases diagnostic."""

    def test_climatology(self, climatology_instance, plot_climatology_instance, test_var):

        gb = climatology_instance
        plotgb = plot_climatology_instance
        var = test_var
        outdir = gb.outputdir

        gb.compute_climatology(var=var, seasonal=True)
        assert isinstance(gb.climatology, xr.Dataset)
        assert isinstance(gb.seasonal_climatology, xr.Dataset)
        assert var in gb.climatology
        assert var in gb.seasonal_climatology
        assert "season" in gb.seasonal_climatology[var].dims
        assert set(gb.seasonal_climatology["season"].values) == {"DJF", "MAM", "JJA", "SON"}

        nc = os.path.join(outdir, "netcdf", f"climatology.annual_climatology.ci.ERA5.era5-hpz3.r1.{var}.nc")
        assert os.path.exists(nc)

        nc_seasonal = os.path.join(outdir, "netcdf", f"climatology.seasonal_climatology.ci.ERA5.era5-hpz3.r1.{var}.nc")
        assert os.path.exists(nc_seasonal)

        plotgb.plot_climatology(data=gb.climatology, var=var, plev=85000)

        pdf = os.path.join(outdir, "pdf", f"climatology.annual_climatology.ci.ERA5.era5-hpz3.r1.{var}.85000.pdf")
        assert os.path.exists(pdf)

        png = os.path.join(outdir, "png", f"climatology.annual_climatology.ci.ERA5.era5-hpz3.r1.{var}.85000.png")
        assert os.path.exists(png)

    def test_bias(self, climatology_instance, plot_biases_instance, test_var):
        gb = climatology_instance
        plotgb = plot_biases_instance
        var = test_var
        outdir = gb.outputdir

        gb.compute_climatology(var=var, seasonal=True, areas=True)
        assert "cell_area" in gb.climatology

        plotgb.plot_bias(data=gb.climatology, data_ref=gb.climatology, var=var, plev=85000, show_stats=True)
        pdf = os.path.join(outdir, "pdf", f"biases.bias.ci.ERA5.era5-hpz3.r1.ERA5.era5-hpz3.{var}.85000.pdf")
        assert os.path.exists(pdf)
        png = os.path.join(outdir, "png", f"biases.bias.ci.ERA5.era5-hpz3.r1.ERA5.era5-hpz3.{var}.85000.png")
        assert os.path.exists(png)

    def test_stat_biases(self, climatology_instance, test_var):
        gb = climatology_instance
        var = test_var
        gb.compute_climatology(var=var, areas=True, plev=85000)
        stat_gb = StatBias()
        result = stat_gb.compute_bias_statistics(data=gb.climatology, data_ref=gb.climatology, var=var)
        assert float(result["mean_bias"].values) == pytest.approx(0.0, abs=1e-12)
        assert float(result["rmse"].values) == pytest.approx(0.0, abs=1e-12)

        # A shorter reference with a 2% offset is significant at about 20% of the grid points: the same points
        # as scipy.stats.ttest_ind on the yearly means, as computed before the vectorisation
        ds_ref = gb.data.sel(time=slice("1992", "1994")) * 1.02
        result = stat_gb.compute_significance_ttest(data=gb.data, data_ref=ds_ref, var=var, alpha=0.05)
        assert isinstance(result, xr.DataArray)
        assert result.dtype == bool
        yearly = [stat_gb.compute_yearly_temporal_means(ds, var).astype("float64") for ds in (gb.data, ds_ref)]
        p_scipy = stats.ttest_ind(*yearly, axis=0, equal_var=False).pvalue
        assert 0 < int(result.sum()) < result.size
        np.testing.assert_array_equal(result, p_scipy < 0.05)

        # The vectorised t-test matches scipy point by point, NaNs and min_samples included
        rng = np.random.default_rng(42)
        model, ref = rng.normal(size=(3, 10)), rng.normal(0.5, 2.0, size=(3, 12))
        model[0, :4] = np.nan  # fewer samples, still enough
        model[1, 2:] = np.nan  # below min_samples
        expected = [stats.ttest_ind(m[np.isfinite(m)], r, equal_var=False).pvalue for m, r in zip(model, ref)]
        expected[1] = np.nan
        np.testing.assert_allclose(stat_gb.ttest_at_grid_point(model, ref), expected)

    def test_bias_with_stat(self, climatology_instance, plot_biases_instance, test_var):
        gb = climatology_instance
        plotgb = plot_biases_instance
        var = test_var
        outdir = gb.outputdir

        gb.compute_climatology(var=var)
        plotgb.plot_bias(
            data=gb.climatology,
            data_ref=gb.climatology,
            var=var,
            plev=85000,
            data_timeseries=gb.data,
            data_ref_timeseries=gb.data,
            show_significance=True,
        )

        pdf = os.path.join(outdir, "pdf", f"biases.bias.ci.ERA5.era5-hpz3.r1.ERA5.era5-hpz3.{var}.85000.pdf")
        assert os.path.exists(pdf)
        png = os.path.join(outdir, "png", f"biases.bias.ci.ERA5.era5-hpz3.r1.ERA5.era5-hpz3.{var}.85000.png")
        assert os.path.exists(png)

    def test_plot_seasonal_climatology(self, climatology_instance, plot_climatology_instance, test_var):
        gb = climatology_instance
        var = test_var
        outdir = gb.outputdir

        gb.compute_climatology(var=var, seasonal=True)

        plot_climatology_instance.plot_seasonal_climatology(
            data=gb.seasonal_climatology, var=var, plev=85000, vmin=0.0, vmax=0.02
        )

        for ext in ("pdf", "png"):
            assert os.path.exists(
                os.path.join(outdir, ext, f"climatology.seasonal_climatology.ci.ERA5.era5-hpz3.r1.{var}.85000.{ext}")
            )

    def test_seasonal_bias(self, climatology_instance, plot_biases_instance, test_var):
        gb = climatology_instance
        plotgb = plot_biases_instance
        var = test_var
        outdir = gb.outputdir

        # Seasonal climatology required (due to parallelisation,
        # earlier tests may not have run on this worker)
        gb.compute_climatology(var=var, seasonal=True)

        plotgb.plot_seasonal_bias(data=gb.seasonal_climatology, data_ref=gb.seasonal_climatology * 0.99, var=var, plev=85000)
        pdf = os.path.join(outdir, "pdf", f"biases.seasonal_bias.ci.ERA5.era5-hpz3.r1.ERA5.era5-hpz3.{var}.85000.pdf")
        assert os.path.exists(pdf)
        png = os.path.join(outdir, "png", f"biases.seasonal_bias.ci.ERA5.era5-hpz3.r1.ERA5.era5-hpz3.{var}.85000.png")
        assert os.path.exists(png)

    @pytest.mark.parametrize(
        "region, expected_proj, zoomed, region_name",
        [
            ("ros", ccrs.PlateCarree(central_longitude=180), True, "ross_sea"),  # box across the dateline, lon 160-210
            ("so", ccrs.Robinson(), False, "southern_ocean"),  # circumpolar polygon, lon -179-180
        ],
    )
    def test_regional_bias_maps(self, climatology_instance, test_var, region, expected_proj, zoomed, region_name):
        """Regional bias maps: zoomed across the dateline, global for circumpolar regions, named after the region."""
        gb = climatology_instance
        var = test_var
        outdir = gb.outputdir
        gb.compute_climatology(var=var, seasonal=True)
        data = gb.select_region(data=gb.climatology, region=region)["data"]
        seasonal = gb.select_region(data=gb.seasonal_climatology, region=region)["data"]

        plotgb = PlotBias(save_format=["png"], dpi=DPI, outputdir=outdir, return_fig=True, loglevel=loglevel)
        _, ax = plotgb.plot_bias(data=data, data_ref=data * 0.99, var=var, plev=85000)
        fig = plotgb.plot_seasonal_bias(data=seasonal, data_ref=seasonal * 0.99, var=var, plev=85000)

        for axis in [ax] + [a for a in fig.axes if hasattr(a, "projection")]:
            assert axis.projection == expected_proj
            assert (np.ptp(axis.get_extent()[:2]) < 90) == zoomed

        # The region in the filename keeps the global plots from being overwritten
        for product in ("bias", "seasonal_bias"):
            png = f"biases.{product}.ci.ERA5.era5-hpz3.r1.ERA5.era5-hpz3.{var}.85000.{region_name}.png"
            assert os.path.exists(os.path.join(outdir, "png", png))

    def test_vertical_climatology(self, climatology_instance, plot_climatology_instance, test_var):
        gb = climatology_instance
        var = test_var
        outdir = gb.outputdir

        gb.compute_climatology(var=var, seasonal=True)
        plot_climatology_instance.plot_vertical_climatology(data=gb.climatology, var=var)

        pdf = os.path.join(outdir, "pdf", f"climatology.vertical_climatology.ci.ERA5.era5-hpz3.r1.{var}.pdf")
        assert os.path.exists(pdf)
        png = os.path.join(outdir, "png", f"climatology.vertical_climatology.ci.ERA5.era5-hpz3.r1.{var}.png")
        assert os.path.exists(png)

    def test_vertical_bias(self, climatology_instance, plot_biases_instance, test_var):
        gb = climatology_instance
        plotgb = plot_biases_instance
        var = test_var
        outdir = gb.outputdir

        # Full vertical profile required (due to parallelisation,
        # earlier tests may have selected a single plev)
        gb.compute_climatology(var=var, seasonal=True)

        plotgb.plot_vertical_bias(data=gb.climatology, data_ref=gb.climatology, var=var, vmin=-0.002, vmax=0.002)
        pdf = os.path.join(outdir, "pdf", f"biases.vertical_bias.ci.ERA5.era5-hpz3.r1.ERA5.era5-hpz3.{var}.pdf")
        assert os.path.exists(pdf)
        png = os.path.join(outdir, "png", f"biases.vertical_bias.ci.ERA5.era5-hpz3.r1.ERA5.era5-hpz3.{var}.png")
        assert os.path.exists(png)

    def test_plev_selection(self, test_var):
        gb = Climatology(catalog="ci", model="ERA5", exp="era5-hpz3", source="monthly", regrid="r100")

        gb.retrieve(var=test_var, plev=85000)
        gb.compute_climatology(var=test_var, plev=85000)
        assert gb.climatology["q"].coords["plev"] == 85000

        with pytest.raises(ValueError):
            gb.retrieve("tprate", plev=85000)

    def test_variables(self):
        gb_local = Climatology(catalog="ci", model="ERA5", exp="era5-hpz3", source="monthly")
        with pytest.raises(Exception) as exc:
            gb_local.retrieve(var="pippo")
        assert isinstance(exc.value, (ValueError, NoDataError))

        gb_local.retrieve(var="tprate", units="mm/day")
        gb_local.compute_climatology(var="tprate")
        assert gb_local.climatology["tprate"].attrs.get("units") == "mm/day"

    def test_formula(self):
        var = "tnlwrf+tnswrf"
        long_name = "Top net radiation"
        short_name = "tnr"
        gb = Climatology(catalog="ci", model="ERA5", exp="era5-hpz3", source="monthly")
        gb.retrieve(formula=True, var=var, long_name=long_name, short_name=short_name)
        gb.compute_climatology()
        assert short_name in gb.climatology.data_vars
        assert gb.data[short_name].attrs.get("long_name") == long_name
        assert gb.data[short_name].attrs.get("short_name") == short_name

    def test_adaptive_stipple_density(self, plot_biases_instance):
        """Test that adaptive stipple_density is computed correctly for different grid resolutions."""

        plotgb = plot_biases_instance
        mock_ax = MagicMock()

        for n_lat, n_lon, target_spacing_deg, expected_density in [
            (180, 360, 2.0, 2),  # r100-like
            (1800, 3600, 2.0, 20),  # hpz10-like
        ]:
            lat = xr.DataArray(np.linspace(-90, 90, n_lat), dims=["lat"])
            lon = xr.DataArray(np.linspace(-180, 180, n_lon), dims=["lon"])
            significance_mask = xr.DataArray(
                np.ones((n_lat, n_lon), dtype=bool),
                coords={"lat": lat, "lon": lon},
                dims=["lat", "lon"],
            )

            # Should not raise and should use adaptive density
            plotgb._add_significance_stippling(
                mock_ax,
                significance_mask,
                lat,
                lon,
                stipple_density=None,
                target_spacing_deg=target_spacing_deg,
            )

            lat_res = abs(float(lat[1] - lat[0]))
            lon_res = abs(float(lon[1] - lon[0]))
            grid_res = min(lat_res, lon_res)
            computed_density = max(1, round(target_spacing_deg / grid_res))
            assert computed_density == expected_density, (
                f"Expected density {expected_density} for grid {n_lat}x{n_lon}, got {computed_density}"
            )
