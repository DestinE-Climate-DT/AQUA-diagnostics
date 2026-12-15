import os

import pytest
import xarray as xr
from matplotlib.patches import PathPatch

import aqua.diagnostics.boxplots.plot_boxplots as plot_boxplots_module
from aqua.diagnostics import Boxplots, PlotBoxplots
from tests.shared_constants import APPROX_REL, DPI, LOGLEVEL

# Tolerance for numerical comparisons
approx_rel = APPROX_REL
loglevel = LOGLEVEL

# pytestmark groups tests that run sequentially on the same worker to avoid conflicts
# These tests use setup_class with shared resources (data fetching, tmp files)
pytestmark = [pytest.mark.diagnostics]


# Common fixtures
@pytest.fixture(scope="module")
def boxplots_instance(tmp_path_factory):
    """Create a Boxplots instance."""
    outputdir = str(tmp_path_factory.mktemp("output"))
    return Boxplots(catalog="ci", model="ERA5", exp="era5-hpz3", source="monthly", outputdir=outputdir)


@pytest.fixture(scope="module")
def plot_boxplots_instance(boxplots_instance):
    """Create a PlotBoxplots instance."""
    return PlotBoxplots(diagnostic="test", dpi=DPI, outputdir=boxplots_instance.outputdir)


class TestBoxplots:
    """Test suite for Boxplots diagnostic."""

    def test_run_basic(self, boxplots_instance, plot_boxplots_instance, mocker):
        """Test basic boxplots run."""
        bp = boxplots_instance
        plotbp = plot_boxplots_instance
        var = ["tnlwrf", "tnswrf"]

        bp.run(var=var, save_netcdf=True)
        assert hasattr(bp, "fldmeans")
        assert isinstance(bp.fldmeans, xr.Dataset)
        assert all(v in bp.fldmeans for v in var)

        outdir = boxplots_instance.outputdir
        nc = os.path.join(outdir, "netcdf", "boxplots.boxplot.ci.ERA5.era5-hpz3.r1.tnlwrf_tnswrf.nc")
        assert os.path.exists(nc)

        plotbp.plot_boxplots(data=bp.fldmeans, data_ref=bp.fldmeans, var=var)

        pdf = os.path.join(outdir, "pdf", "test.boxplot.ci.ERA5.era5-hpz3.r1.ERA5.era5-hpz3.tnlwrf_tnswrf.pdf")
        assert os.path.exists(pdf)

        spy = mocker.spy(plot_boxplots_module, "boxplot")
        plotbp.plot_boxplots(data=bp.fldmeans, data_ref=bp.fldmeans, var=var, anomalies=True, add_mean_line=True)
        png = os.path.join(outdir, "png", "test.boxplot.ci.ERA5.era5-hpz3.r1.ERA5.era5-hpz3.tnlwrf_tnswrf.png")
        assert os.path.exists(png)

        # the absolute means are written at the centre of their box
        _, ax = spy.spy_return
        boxes = [patch.get_path().vertices[:, 0] for patch in ax.patches if isinstance(patch, PathPatch)]
        assert [text.get_position()[0] for text in ax.texts] == pytest.approx([(x.min() + x.max()) / 2 for x in boxes])

    def test_run_with_units(self, boxplots_instance, plot_boxplots_instance, mocker):
        """Test boxplots run with custom units: the anomaly y-axis label follows them."""
        bp = boxplots_instance
        bp.run(var="tprate", units="mm/day", save_netcdf=True)
        assert bp.fldmeans["tprate"].attrs.get("units") == "mm/day"

        spy = mocker.spy(plot_boxplots_module, "boxplot")
        plot_boxplots_instance.plot_boxplots(data=bp.fldmeans, data_ref=bp.fldmeans, var=["tprate"], anomalies=True)
        _, ax = spy.spy_return
        assert "mm" in ax.get_ylabel()
