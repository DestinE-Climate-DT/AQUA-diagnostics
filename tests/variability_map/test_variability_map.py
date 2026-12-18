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


@pytest.fixture
def variability_map_instance():
    """Create a fresh VariabilityMap instance for each test."""
    vm = VariabilityMap(
        catalog="ci",
        model="ERA5",
        exp="era5-hpz3",
        source="monthly",
        regrid="r100",
        var="2t",
    )
    return vm


@pytest.fixture
def test_var():
    return "2t"


class TestVariabilityMap:
    def test_variability_map(self, variability_map_instance, tmp_path):
        """Test the variability map calculation."""
        vm = variability_map_instance
        outdir = str(tmp_path)

        vm.run(outputdir=str(tmp_path))

        assert isinstance(vm.data_std, xr.DataArray)
        assert vm.data_std.name == "2t"

        assert "time" not in vm.data_std.dims
        assert "lat" in vm.data_std.dims
        assert "lon" in vm.data_std.dims

        # Standard deviation must be non-negative.
        # NaN values are allowed.
        valid = vm.data_std.dropna(dim="lat", how="all")
        valid = valid.dropna(dim="lon", how="all")

        assert float(valid.min()) >= 0.0

        # Check that the NetCDF was generated
        nc_files = glob.glob(os.path.join(outdir, "netcdf", "*.nc"))
        assert len(nc_files) > 0, "NetCDF file was not saved."

    def test_variability_map_values(self, variability_map_instance, tmp_path):
        """Test that the calculated standard deviation is correct."""
        vm = variability_map_instance

        expected_vm = VariabilityMap(
            catalog="ci",
            model="ERA5",
            exp="era5-hpz3",
            source="monthly",
            regrid="r100",
            var="2t",
        )

        expected_vm.retrieve()

        expected = expected_vm.data.std(
            dim="time",
            skipna=True,
        ).compute()

        vm.run(outputdir=str(tmp_path))

        xr.testing.assert_allclose(
            vm.data_std,
            expected,
        )

    def test_variability_map_metadata(self, variability_map_instance, tmp_path):
        """Test metadata of the variability map."""
        vm = variability_map_instance

        vm.run(outputdir=str(tmp_path))

        assert vm.data_std.attrs.get("short_name") == "2t"
        assert "long_name" in vm.data_std.attrs
        assert "units" in vm.data_std.attrs

    def test_not_enough_timesteps(self, variability_map_instance):
        """A single time step is not enough to compute a STD."""
        variability_map_instance.retrieve()
        first_day = pd.Timestamp(variability_map_instance.data.time.values[0]).strftime("%Y-%m-%d")
        vm = VariabilityMap(
            catalog="ci", model="ERA5", exp="era5-hpz3", source="monthly", var="2t", startdate=first_day, enddate=first_day
        )
        with pytest.raises(NotEnoughDataError):
            vm.run(save_netcdf=False)

    def test_units_conversion(self):
        """Units given to the class are applied at retrieve."""
        vm = VariabilityMap(catalog="ci", model="ERA5", exp="era5-hpz3", source="monthly", var="2t", units="degC")
        vm.retrieve()
        assert vm.data.attrs["units"] == "degC"
        assert float(vm.data.max()) < 100

    def test_variables(self, test_var):
        """Test variable selection during retrieval."""
        vm = VariabilityMap(
            catalog="ci",
            model="ERA5",
            exp="era5-hpz3",
            source="monthly",
            var=test_var,
        )

        vm.retrieve()

        assert isinstance(vm.data, xr.DataArray)
        assert vm.data.name == test_var

    def test_dataset_info(self, variability_map_instance):
        """The map carries what the plots read: period and realization."""
        vm = variability_map_instance
        vm.run(save_netcdf=False)

        assert vm.data_std.attrs["AQUA_startdate"] == time_to_string(vm.startdate)
        assert vm.data_std.attrs["AQUA_enddate"] == time_to_string(vm.enddate)
        assert vm.data_std.attrs["AQUA_realization"] == vm.realization

    def test_region(self, tmp_path):
        """The data are selected on the region, which is also in the filename."""
        vm = VariabilityMap(
            catalog="ci", model="ERA5", exp="era5-hpz3", source="monthly", regrid="r100", var="2t", region="agulhas"
        )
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

    def test_plot_computed_maps(self, variability_map_instance, plotvm, tmp_path):
        """From the computation to the figures, on a region selected from the global map."""
        vm = variability_map_instance
        vm.run(save_netcdf=False)
        region = vm.select_region(vm.data_std, region="agulhas")["data"]
        plotvm.plot(region, proj="plate_carree")
        plotvm.plot_diff(region * 1.1, region, proj="plate_carree")

        prefix, suffix = "variability_map.variability_map", "2t.agulhas.png"
        assert sorted(self.png_names(tmp_path)) == [
            f"{prefix}.ci.ERA5.era5-hpz3.r1.{suffix}",
            f"{prefix}_difference.ci.ERA5.era5-hpz3.r1.ci.ERA5.era5-hpz3.{suffix}",
        ]
