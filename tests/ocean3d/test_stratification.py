from pathlib import Path
from unittest.mock import MagicMock

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from cartopy.mpl.gridliner import Gridliner

from aqua.diagnostics.ocean_stratification import PlotMLD, PlotStratification
from aqua.diagnostics.ocean_stratification.mld_profiles import plot_maps
from aqua.diagnostics.ocean_stratification.stratification import Stratification
from tests.shared_constants import APPROX_REL, DPI, LOGLEVEL, assert_nonempty

loglevel = LOGLEVEL
approx_rel = APPROX_REL * 10
dpi = DPI

# --- Constants ---
# Expected values valid with aqua-core >=1.0.0a6, which renames the FESOM/NEMO
# vertical coordinate 'level' -> 'depth' (CoordIdentifier NEMO-layers rule).
# They refer to the DJF climatology, the season config-ocean3d-stratification pairs
# with both regions used here (Labrador Sea for the profiles, Arctic for the MLD map).
# EXPECTED_MLD_MEAN is the flat average of the 2D MLD field, not the fldmean scalar the
# dim_mean run used to produce: MLD is now taken from the map branch, as in production.
# EXPECTED_RHO uses cell centres in the IHO Labrador Sea polygon ('ls', default frac_threshold null).
# Verified on main with explicit null; explicit 0.0 reproduces the previous reference, 26.77830879.
EXPECTED_MLD_MEAN = 45.12769451
EXPECTED_RHO = 26.85266771
# The climatology comes before the region in the filenames, lower cased as all the keys
PLOT_STEM = "ocean_stratification.{product}.ci.FESOM.hpz3.r1.djf.{region}"
NC_STEM = "stratification.{product}.ci.FESOM.hpz3.r1.djf.{region}"

pytestmark = [pytest.mark.diagnostics, pytest.mark.xdist_group(name="ocean_stratification")]


# --- Fixtures ---


@pytest.fixture(scope="session")
def strat_config():
    return {
        "init": {
            "catalog": "ci",
            "model": "FESOM",
            "exp": "hpz3",
            "source": "monthly-3d",
            "regrid": "r100",
            "loglevel": loglevel,
        },
        "run": {
            "var": ["thetao", "so"],
            "climatology": "DJF",
        },
        "dim_mean": ["lat", "lon"],
        # Each production section gets its own region, zipped with its local winter:
        # stratification runs 'ls' with DJF, mld runs 'arctic' with DJF.
        "profile_region": "ls",
        "map_region": "arctic",
    }


@pytest.fixture(scope="module")
def strat_dimean_result(tmp_path_factory, strat_config):
    """Mirror the 'stratification' section of the CLI: dim_mean, mld=False.

    Stratification.run switches on `mld` to decide *which* product it writes, so this
    is the only fixture exercising the 'stratification' netCDF product and the vertical
    profiles PlotStratification consumes.
    """
    tmp_path = tmp_path_factory.mktemp("strat_dimean")
    strat = Stratification(**strat_config["init"])
    strat.run(
        **strat_config["run"],
        region=strat_config["profile_region"],
        dim_mean=strat_config["dim_mean"],
        mld=False,
        outputdir=tmp_path,
    )
    return strat, tmp_path


@pytest.fixture(scope="module")
def strat_map_result(tmp_path_factory, strat_config):
    """Mirror the 'mld' section of the CLI: no dim_mean, mld=True.

    Writes the 'mld' netCDF product and leaves MLD as the 2D field PlotMLD needs.
    Runs on 'arctic': set_extent and set_central_lat_lon in PlotMLD have dedicated
    arctic/antarctic branches, and those are the only regions production plots.
    """
    tmp_path = tmp_path_factory.mktemp("strat_map")
    strat = Stratification(**strat_config["init"])
    strat.run(**strat_config["run"], region=strat_config["map_region"], mld=True, outputdir=tmp_path)
    return strat, tmp_path


@pytest.fixture(scope="module")
def stratification_plot(strat_dimean_result):
    """Run PlotStratification once, saving PNG.

    The reference has no dataset level 'model' and 'exp', as when it is not saved (save_netcdf: false):
    they are written by save_netcdf, so the plot has to describe it from its variable attributes.
    """
    strat, tmp_path = strat_dimean_result
    data = strat.data
    obs = data * 1.2
    obs.attrs = {k: v for k, v in obs.attrs.items() if k not in ("model", "exp")}
    PlotStratification(
        data=data,
        obs=obs,
        loglevel=loglevel,
        outputdir=tmp_path,
    ).plot_stratification(save_format=["png"], dpi=dpi)
    return tmp_path


@pytest.fixture(scope="module")
def mld_plot(strat_map_result, strat_config):
    """Run PlotMLD once, saving PNG.

    region and proj_name are passed explicitly as cli_ocean_stratification does: the
    polar Orthographic projection is the fragile cartopy path and the only one used
    in production, while the default PlateCarree exercises the generic fallback.
    """
    strat, tmp_path = strat_map_result
    PlotMLD(
        data=strat.data[["mld"]],
        obs=strat.data[["mld"]] * 2,
        outputdir=tmp_path,
        loglevel=loglevel,
    ).plot_mld(region=strat_config["map_region"], proj_name="Orthographic", save_format=["png"], dpi=dpi)
    return tmp_path


@pytest.mark.parametrize(
    "proj", [ccrs.PlateCarree(central_longitude=-55), ccrs.Orthographic(central_longitude=-55, central_latitude=55)]
)
def test_mld_maps_label_coordinates_once(proj):
    """Each map gets one set of coordinate labels, from plot_single_map only for the Orthographic projection."""
    mld = xr.DataArray(np.arange(150.0).reshape(10, 15), coords={"lat": np.arange(50, 60), "lon": np.arange(-62, -47)})
    fig = plot_maps(maps=[mld, mld], proj=proj, extent=[-62, -48, 50, 59], cyclic_lon=False, return_fig=True)

    assert [sum(isinstance(child, Gridliner) for child in ax.get_children()) for ax in fig.axes[:2]] == [1, 1]
    plt.close(fig)


@pytest.mark.parametrize("data_max, obs_max", [(1226.0, 56.0), (56.0, 1226.0)])
def test_mld_colorbar_covers_both_maps(data_max, obs_max):
    """Outside the polar regions, the shared colorbar reaches the deeper of the two mixed layers."""
    plot = object.__new__(PlotMLD)
    plot.logger = MagicMock()
    plot.region = "labrador_sea"
    plot.data = xr.Dataset({"mld": ("lat", [0.0, data_max])})
    plot.obs = xr.Dataset({"mld": ("lat", [0.0, obs_max])})
    plot.set_cbar_limits()

    assert plot.vmax == 1250


def test_mld_map(strat_map_result):
    """MLD stays a 2D field, which is what PlotMLD and the 'mld' product need."""
    strat, _ = strat_map_result
    mld = strat.data["mld"]
    assert set(mld.dims) == {"lat", "lon"}
    assert mld.mean().values == pytest.approx(EXPECTED_MLD_MEAN, rel=approx_rel)


def test_rho_value(strat_dimean_result):
    strat, _ = strat_dimean_result
    assert strat.data["rho"].isel({strat.vert_coord: 1}).values == pytest.approx(EXPECTED_RHO, rel=approx_rel)


def test_uncertainty_saved_with_profile(strat_dimean_result):
    """Temporal std is stored next to the DJF profile, on the same vertical axis."""
    strat, _ = strat_dimean_result
    for var in ["thetao_std", "so_std", "rho_std"]:
        assert var in strat.data
        assert strat.vert_coord in strat.data[var].dims
        values = strat.data[var].values
        finite = values[np.isfinite(values)]
        assert finite.size > 0
        assert (finite >= 0).all()


@pytest.mark.parametrize(
    "result_fixture, product, region",
    [
        ("strat_dimean_result", "stratification", "labrador_sea"),
        ("strat_map_result", "mld", "arctic"),
    ],
)
def test_netcdf_output(request, result_fixture, product, region):
    """The mld flag selects the product name, so both branches need their own file."""
    _, tmp_path = request.getfixturevalue(result_fixture)
    nc = Path(tmp_path) / "netcdf" / f"{NC_STEM.format(product=product, region=region)}.nc"
    assert_nonempty(nc)


@pytest.mark.parametrize(
    "plot_fixture, product, region, ext",
    [
        ("stratification_plot", "stratification", "labrador_sea", "png"),
        ("mld_plot", "mld", "arctic", "png"),
    ],
)
def test_plot_output(request, plot_fixture, product, region, ext):
    tmp_path = request.getfixturevalue(plot_fixture)
    path = Path(tmp_path) / ext / f"{PLOT_STEM.format(product=product, region=region)}.{ext}"
    assert_nonempty(path)


def _stratification_plotter(data, obs=None):
    """Build PlotStratification with the climatology label that set_description reads."""
    plot = PlotStratification(data=data, obs=obs, loglevel=loglevel)
    plot.clim_time = data.attrs.get("AQUA_stratification_climatology", "Total")
    return plot


def test_description_mentions_uncertainty_when_std_present(strat_dimean_result):
    """The caption names the ±1σ bands when the profile dataset carries temporal std."""
    strat, _ = strat_dimean_result
    plot = _stratification_plotter(strat.data, obs=strat.data * 1.2)
    plot.set_description()

    assert "±1σ uncertainty bands" in plot.description
    assert plot.vars == ["thetao", "so", "rho"]


def test_description_omits_uncertainty_without_std(strat_dimean_result):
    """Profiles without std keep the original caption, with no uncertainty sentence."""
    strat, _ = strat_dimean_result
    data = strat.data[["thetao", "so", "rho"]]
    plot = _stratification_plotter(data, obs=data * 1.2)
    plot.set_description()

    assert "uncertainty" not in plot.description
    assert plot.description.endswith(".")


def _bare_stratification(data, climatology):
    """Build a Stratification carrying only what compute_climatology reads."""
    strat = object.__new__(Stratification)
    strat.logger = MagicMock()
    strat.data = data
    strat.climatology = climatology
    return strat


@pytest.fixture
def monthly_dataset():
    """Two years of monthly data, enough to group by either month or season."""
    time = xr.date_range("1990-01-01", periods=24, freq="MS")
    return xr.Dataset({"thetao": ("time", np.arange(24.0))}, coords={"time": time})


@pytest.mark.parametrize("climatology", ["January", "DJF"])
def test_compute_climatology_selects_single_slice(monthly_dataset, climatology):
    """A month name or a season name collapses time onto the requested slice, labelled by name."""
    strat = _bare_stratification(monthly_dataset, climatology)
    strat.compute_climatology(climatology=climatology)

    assert "time" not in strat.data.dims
    assert strat.data["time"].item() == climatology
    assert strat.data.attrs["AQUA_stratification_climatology"] == climatology


@pytest.mark.parametrize("climatology, expected_ntime", [("month", 12), ("season", 4), ("year", 2), ("total", None)])
def test_compute_climatology_reduces_time_for_documented_values(monthly_dataset, climatology, expected_ntime):
    """Every value advertised in the run/compute_climatology docstrings must reduce time.

    Stratification.run loads the climatology of the whole field into memory before
    selecting regions, so a value that left time untouched would load every time step.
    'month' is the default of Stratification.run.
    """
    strat = _bare_stratification(monthly_dataset, climatology)
    strat.compute_climatology(climatology=climatology)

    assert strat.data.sizes.get("time") == expected_ntime
    assert strat.data.attrs["AQUA_stratification_climatology"] == climatology


def test_compute_climatology_rejects_unknown_value(monthly_dataset):
    """An unknown value raises instead of silently leaving the data unreduced."""
    strat = _bare_stratification(monthly_dataset, "Jan")
    with pytest.raises(ValueError, match="Unknown climatology 'Jan'"):
        strat.compute_climatology(climatology="Jan")


@pytest.mark.parametrize(
    "result_fixture, region_key, mld, variables",
    [
        ("strat_dimean_result", "profile_region", False, ["thetao", "so", "rho", "thetao_std", "so_std", "rho_std"]),
        ("strat_map_result", "map_region", True, ["mld"]),
    ],
)
def test_load_roundtrip(request, strat_config, result_fixture, region_key, mld, variables):
    """A run that only plots finds on disk exactly what the CLI hands to the plots after a run.

    The consumer never retrieves: catalog, realization and region name are rebuilt without data access.
    """
    producer, tmp_path = request.getfixturevalue(result_fixture)
    key = (strat_config[region_key], strat_config["run"]["climatology"])
    consumer_init = {"model": "FESOM", "exp": "hpz3", "source": "monthly-3d", "loglevel": loglevel}
    load_args = {"outputdir": tmp_path, "regions": key[0], "climatology": key[1], "mld": mld}

    # Asking for the period of the run also exercises the date check of load_netcdf, which reads the
    # dataset attributes: MLD used to be saved as a DataArray, with no dataset attributes at all.
    consumer = Stratification(**consumer_init, startdate=producer.startdate, enddate=producer.enddate)
    consumer.load(**load_args)

    produced = producer.processed_data[key][variables]
    loaded = consumer.processed_data[key]
    assert list(loaded.data_vars) == variables
    xr.testing.assert_allclose(loaded, produced)
    # The dataset attributes the plots read survived the round trip
    for attr in ["AQUA_region", "AQUA_stratification_climatology", "startdate", "enddate"]:
        assert loaded.attrs[attr] == produced.attrs[attr]

    # A file written for another period is not loaded, and does not wipe what is already in memory
    other = Stratification(**consumer_init, startdate=producer.startdate, enddate="1991-12-01")
    other.processed_data[key] = produced
    other.load(**load_args)
    assert other.processed_data[key] is produced
