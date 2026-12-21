import os

import matplotlib
import pytest
import xarray as xr

from aqua.diagnostics.teleconnections import NAO, PlotNAO
from tests.shared_constants import APPROX_REL, DPI, LOGLEVEL

# pytest approximation, to bear with different machines
approx_rel = APPROX_REL
loglevel = LOGLEVEL
# ruff: noqa: N806


@pytest.mark.diagnostics
def test_nao(tmp_path):
    """
    Test that the NAO class works
    """
    init_dict = {"model": "IFS", "exp": "test-tco79", "source": "teleconnections", "loglevel": loglevel}

    # Init test
    nao = NAO(**init_dict)
    nao.retrieve()
    assert nao.data is not None, "Data should not be None"
    assert nao.data.AQUA_startdate == "1989-01-01", "Start date should be '1989-01-01'"
    assert nao.data.AQUA_enddate == "1995-12-01", "End date should be '1995-12-01'"

    # Index computation and saving, checking also attributes
    nao.compute_index()
    assert nao.index is not None, "Index should not be None"
    assert nao.index[4].values == pytest.approx(0.21909582, rel=approx_rel)
    assert nao.index.AQUA_startdate == "1989-01-01"
    assert nao.index.AQUA_enddate == "1995-12-01"

    nao.save_netcdf(nao.index, diagnostic="nao", diagnostic_product="index", outputdir=tmp_path)
    netcdf_path = os.path.join(tmp_path, "netcdf")
    filename = "nao.index.ci.IFS.test-tco79.r1.nc"
    assert (os.path.exists(os.path.join(netcdf_path, filename))) is True
    with xr.open_dataset(os.path.join(netcdf_path, filename)) as saved:
        assert saved.attrs["AQUA_startdate"] == "1989-01-01"

    # Regression and correlation computation
    reg_DJF = nao.compute_regression(season="DJF")
    # Saving keeps the result in memory, so that the plots do not compute it again
    nao.save_netcdf(reg_DJF, diagnostic="nao", diagnostic_product="regression", outputdir=tmp_path)
    assert reg_DJF.chunks is None
    assert reg_DJF.isel(lon=4, lat=23).values == pytest.approx(80.99873476, rel=approx_rel)
    cor = nao.compute_correlation()
    assert cor.isel(lon=4, lat=23).values == pytest.approx(0.00220419, rel=approx_rel)

    # Plotting
    plot_ref = PlotNAO(loglevel=loglevel, indexes=nao.index, ref_indexes=nao.index, outputdir=tmp_path)

    # Index plotting
    fig, _ = plot_ref.plot_index()
    description = plot_ref.set_index_description()
    assert "index" in description
    assert isinstance(fig, matplotlib.figure.Figure), "Figure should be a matplotlib Figure"
    plot_ref.save_plot(fig, diagnostic_product="index", metadata={"description": description}, dpi=DPI)
    assert (os.path.exists(os.path.join(tmp_path, "png", "nao.index.ci.IFS.test-tco79.r1.ci.IFS.test-tco79.png"))) is True

    # Regression plotting
    reg_DJF.load()
    fig_reg = plot_ref.plot_maps(maps=reg_DJF, ref_maps=reg_DJF, statistic="regression")
    assert isinstance(fig_reg, matplotlib.figure.Figure), "Figure should be a matplotlib Figure"
    description = plot_ref.set_map_description(maps=reg_DJF, ref_maps=reg_DJF, statistic="regression")
    assert "regression" in description.lower()
    assert "DJF" in description
    plot_ref.save_plot(
        fig_reg, diagnostic_product="regression_DJF", metadata={"description": description}, format="pdf", dpi=DPI
    )
    assert (
        os.path.exists(os.path.join(tmp_path, "pdf", "nao.regression_djf.ci.IFS.test-tco79.r1.ci.IFS.test-tco79.pdf"))
    ) is True

    # Correlation plotting
    plot_single = PlotNAO(loglevel=loglevel, indexes=nao.index, outputdir=tmp_path)
    cor.load()
    fig_cor = plot_single.plot_maps(maps=cor, statistic="correlation")
    assert isinstance(fig_cor, matplotlib.figure.Figure), "Figure should be a matplotlib Figure"
    description = plot_single.set_map_description(maps=cor, statistic="correlation")
    assert "correlation" in description.lower()
    plot_single.save_plot(
        fig_cor, diagnostic_product="correlation", metadata={"description": description}, format="pdf", dpi=DPI
    )
    assert (os.path.exists(os.path.join(tmp_path, "pdf", "nao.correlation.ci.IFS.test-tco79.r1.pdf"))) is True

    # Not implemented maps
    fig_not_implemented = plot_ref.plot_maps(maps=[reg_DJF, reg_DJF], ref_maps=reg_DJF, statistic="not_implemented")
    assert fig_not_implemented is None, "Plotting with not implemented statistic should return None"
    fig_not_implemented = plot_ref.plot_maps(maps=reg_DJF, ref_maps=[reg_DJF, reg_DJF], statistic="regression")
    assert fig_not_implemented is None, "Plotting with not implemented statistic should return None"
    fig_not_implemented = plot_ref.plot_maps(maps=[reg_DJF, reg_DJF], ref_maps=[reg_DJF, reg_DJF], statistic="regression")
    assert fig_not_implemented is None, "Plotting with not implemented statistic should return None"
