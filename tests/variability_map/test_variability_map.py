import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from aqua.core.exceptions import NotEnoughDataError
from aqua.core.util import time_to_string
from aqua.diagnostics import PlotVariabilityMap, VariabilityMap
from tests.shared_constants import DPI, LOGLEVEL

PLOT_MODULE = "aqua.diagnostics.variability_map.plot_variability_map"

pytestmark = [
    pytest.mark.diagnostics,
    pytest.mark.xdist_group(name="diagnostic_setup_class"),
]


DATASET = {"catalog": "ci", "model": "ERA5", "exp": "era5-hpz3", "source": "monthly", "var": "2t"}


@pytest.fixture(scope="module")
def netcdf_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("variability_map")


@pytest.fixture(scope="module")
def computed_map(netcdf_dir):
    """A VariabilityMap computed and saved once for the whole module: the tests must not modify it."""
    vm = VariabilityMap(**DATASET, regrid="r100")
    vm.run(outputdir=str(netcdf_dir))
    return vm


class TestVariabilityMap:
    def test_variability_map(self, computed_map, netcdf_dir):
        """Test the variability map and its NetCDF."""
        data_std = computed_map.data_std
        assert isinstance(data_std, xr.DataArray)
        assert data_std.name == "2t"
        assert set(data_std.dims) == {"lat", "lon"}
        assert float(data_std.min()) >= 0.0
        assert len(glob.glob(os.path.join(str(netcdf_dir), "netcdf", "*.global.nc"))) == 1

    def test_variability_map_values(self, computed_map):
        """Test that the calculated standard deviation is correct."""
        vm = VariabilityMap(**DATASET, regrid="r100")
        vm.retrieve()
        assert isinstance(vm.data, xr.DataArray)
        assert vm.data.name == "2t"
        xr.testing.assert_allclose(computed_map.data_std, vm.data.std(dim="time", skipna=True).compute())

    def test_variability_map_metadata(self, computed_map):
        """The map carries what the plots read: names, units, period and realization."""
        attrs = computed_map.data_std.attrs
        assert attrs["short_name"] == "2t"
        assert "long_name" in attrs
        assert "units" in attrs
        assert attrs["AQUA_startdate"] == time_to_string(computed_map.startdate)
        assert attrs["AQUA_enddate"] == time_to_string(computed_map.enddate)
        assert attrs["AQUA_realization"] == computed_map.realization

    def test_not_enough_timesteps(self, computed_map):
        """A single time step is not enough to compute a STD."""
        first_day = pd.Timestamp(computed_map.startdate).strftime("%Y-%m-%d")
        vm = VariabilityMap(**DATASET, startdate=first_day, enddate=first_day)
        with pytest.raises(NotEnoughDataError):
            vm.run(save_netcdf=False)

    @pytest.mark.parametrize(
        "anomalies, detrend, preprocessing",
        [(True, False, "anomalies"), (False, True, "detrended"), (True, True, "detrended_anomalies")],
    )
    def test_preprocessing(self, computed_map, tmp_path, anomalies, detrend, preprocessing):
        """STD of the anomalies and of the detrended data, in their own file."""
        vm = VariabilityMap(**DATASET, regrid="r100", anomalies=anomalies, detrend=detrend)
        vm.retrieve()
        data = vm.data
        if anomalies:
            data = data.groupby("time.month") - data.groupby("time.month").mean("time")
        if detrend:
            fit = data.polyfit("time", 1, skipna=True)
            data = data - xr.polyval(data["time"], fit.polyfit_coefficients)
        expected = data.std(dim="time").compute()
        vm.compute_std()
        vm.save_netcdf(outputdir=str(tmp_path))

        xr.testing.assert_allclose(vm.data_std, expected)
        attrs = vm.data_std.attrs
        assert attrs["AQUA_preprocessing"] == preprocessing
        assert attrs["AQUA_startdate"] == computed_map.data_std.attrs["AQUA_startdate"]
        assert len(glob.glob(os.path.join(str(tmp_path), "netcdf", f"*.global.{preprocessing}.nc"))) == 1
        if anomalies:
            # Without the seasonal cycle the 2 metre temperature varies much less
            assert float(vm.data_std.mean()) < float(computed_map.data_std.mean())

    def test_anomalies_need_every_month_twice(self, computed_map):
        """With a single year every anomaly would be zero."""
        year = pd.Timestamp(computed_map.startdate).year
        vm = VariabilityMap(**DATASET, startdate=f"{year}-01-01", enddate=f"{year}-12-31", anomalies=True)
        with pytest.raises(NotEnoughDataError):
            vm.run(save_netcdf=False)

    def test_units_conversion(self):
        """Units given to the class are applied at retrieve."""
        vm = VariabilityMap(**DATASET, units="degC")
        vm.retrieve()
        assert vm.data.attrs["units"] == "degC"
        assert float(vm.data.max()) < 100

    def test_region(self, tmp_path):
        """The data are selected on the region, which is also in the filename."""
        vm = VariabilityMap(**DATASET, regrid="r100", region="agulhas")
        vm.run(outputdir=str(tmp_path))

        assert vm.data_std.attrs["AQUA_region"] == "Agulhas"
        assert float(vm.data_std.lat.min()) >= -50 and float(vm.data_std.lat.max()) <= -10
        assert float(vm.data_std.lon.min()) >= 5 and float(vm.data_std.lon.max()) <= 50
        assert len(glob.glob(os.path.join(str(tmp_path), "netcdf", "*.agulhas.nc"))) == 1


class TestPlotVariabilityMap:
    """Plots of synthetic maps: titles and filenames come from the attributes."""

    @staticmethod
    def std_map(value=1.0, model="IFS", nlat=18, **attrs):
        lat, lon = np.linspace(-85, 85, nlat), np.arange(5.0, 360.0, 10.0)
        data = value * (2 + np.cos(np.deg2rad(lat))[:, None] * np.ones(lon.size))
        info = {"AQUA_catalog": "ci", "AQUA_model": model, "AQUA_exp": "exp", "AQUA_realization": "r3"}
        info.update({"AQUA_startdate": "1990-01-01", "AQUA_enddate": "1990-12-31", "long_name": "SSH", "units": "m", **attrs})
        return xr.DataArray(data, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}, name="zos", attrs=info)

    @pytest.fixture
    def plotvm(self, tmp_path):
        return PlotVariabilityMap(outputdir=str(tmp_path), save_format="png", dpi=DPI, loglevel=LOGLEVEL)

    @staticmethod
    def png_names(tmp_path):
        return [os.path.basename(path) for path in glob.glob(os.path.join(str(tmp_path), "png", "*.png"))]

    @pytest.mark.parametrize("limits", [{}, {"vmin": 0.0, "vmax": 10.0}])
    @pytest.mark.parametrize("attrs, region", [({}, "global"), ({"AQUA_region": "Agulhas"}, "agulhas")])
    def test_plot(self, plotvm, tmp_path, limits, attrs, region):
        plotvm.plot(self.std_map(**attrs), **limits)
        assert self.png_names(tmp_path) == [f"variability_map.variability_map.ci.IFS.exp.r3.zos.{region}.png"]

    @pytest.mark.parametrize(
        "limits, sym", [({}, True), ({"vmin_diff": -1}, True), ({"vmin_diff": -1, "vmax_diff": 2}, False)]
    )
    def test_plot_diff(self, plotvm, tmp_path, mocker, limits, sym):
        """The limits are used when both are given, otherwise the colorbar is symmetric."""
        plot = mocker.patch(f"{PLOT_MODULE}.plot_single_map_diff", return_value=plt.subplots())
        plotvm.plot_diff(self.std_map(2.0), self.std_map(model="AVISO"), **limits)

        assert plot.call_args.kwargs["sym"] is sym
        # None: the common size of the maps
        assert plot.call_args.kwargs["figsize"] is None
        assert self.png_names(tmp_path) == [
            "variability_map.variability_map_difference.ci.IFS.exp.r3.ci.AVISO.exp.zos.global.png"
        ]

    def test_plot_preprocessing(self, plotvm, tmp_path, mocker):
        """The preprocessing of the maps is in the titles and in the filenames."""
        plot = mocker.patch(f"{PLOT_MODULE}.plot_single_map", return_value=plt.subplots())
        plot_diff = mocker.patch(f"{PLOT_MODULE}.plot_single_map_diff", return_value=plt.subplots())
        attrs = {"AQUA_preprocessing": "detrended_anomalies"}
        plotvm.plot(self.std_map(**attrs))
        plotvm.plot_diff(self.std_map(2.0, **attrs), self.std_map(model="AVISO", **attrs))

        # The title builder writes the variable in lower case
        assert "ssh detrended anomalies" in plot.call_args.kwargs["title"].lower()
        assert "ssh detrended anomalies" in plot_diff.call_args.kwargs["title"].lower()
        assert sorted(self.png_names(tmp_path)) == [
            "variability_map.variability_map.ci.IFS.exp.r3.zos.global.detrended_anomalies.png",
            "variability_map.variability_map_difference.ci.IFS.exp.r3.ci.AVISO.exp.zos.global.detrended_anomalies.png",
        ]

    def test_plot_diff_where_the_reference_has_data(self, plotvm, mocker):
        plot = mocker.patch(f"{PLOT_MODULE}.plot_single_map_diff", return_value=plt.subplots())
        ref = self.std_map(model="AVISO")
        plotvm.plot_diff(self.std_map(2.0), ref.where(ref.lat < 60))

        data = plot.call_args.kwargs["data"]
        assert data.sel(lat=slice(60, None)).isnull().all()
        assert data.sel(lat=slice(None, 60)).notnull().all()

    @pytest.mark.parametrize(
        "region, lon, cyclic", [(None, slice(None), True), ("Agulhas", slice(5, 50), False), ("Tropics", slice(None), True)]
    )
    def test_cyclic_point_only_around_the_globe(self, plotvm, mocker, region, lon, cyclic):
        """A cyclic point on a regional map would draw a wrong column at its eastern edge."""
        plot = mocker.patch(f"{PLOT_MODULE}.plot_single_map", return_value=plt.subplots())
        plot_diff = mocker.patch(f"{PLOT_MODULE}.plot_single_map_diff", return_value=plt.subplots())
        data = self.std_map(**({"AQUA_region": region} if region else {})).sel(lon=lon)
        plotvm.plot(data)
        plotvm.plot_diff(data, data)

        assert plot.call_args.kwargs["cyclic_lon"] is cyclic
        assert plot_diff.call_args.kwargs["cyclic_lon"] is cyclic

    def test_plot_diff_on_different_grids(self, plotvm):
        with pytest.raises(ValueError):
            plotvm.plot_diff(self.std_map(), self.std_map(model="AVISO", nlat=20))

    def test_plot_computed_maps(self, computed_map, plotvm, tmp_path):
        """From the computation to the figures, on a region selected from the global map."""
        region = computed_map.select_region(computed_map.data_std, region="agulhas")["data"]
        plotvm.plot(region, proj="plate_carree")
        plotvm.plot_diff(region * 1.1, region, proj="plate_carree")

        prefix, suffix = "variability_map.variability_map", "2t.agulhas.png"
        assert sorted(self.png_names(tmp_path)) == [
            f"{prefix}.ci.ERA5.era5-hpz3.r1.{suffix}",
            f"{prefix}_difference.ci.ERA5.era5-hpz3.r1.ci.ERA5.era5-hpz3.{suffix}",
        ]
