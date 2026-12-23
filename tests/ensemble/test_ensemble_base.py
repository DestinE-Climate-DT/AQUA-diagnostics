"""
Tests for the BaseMixin class
in the ensemble module.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from PIL import Image

from aqua.diagnostics.ensemble.base import BaseMixin

pytestmark = [pytest.mark.diagnostics, pytest.mark.ensemble]


class TestBaseMixin:
    """
    Test suite for the BaseMixin class.
    """

    def test_initialization_single(self):
        """
        Test BaseMixin initialization
        with single-item lists.
        """
        base = BaseMixin(
            diagnostic_name="test_diag",
            diagnostic_product="test_prod",
            catalog_list=["catalogA"],
            model_list=["modelA"],
            exp_list=["expA"],
            source_list=["sourceA"],
        )
        assert base.catalog == "catalogA"
        assert base.model == "modelA"
        assert base.exp == "expA"
        assert base.source == "sourceA"
        assert base.diagnostic_name == "test_diag"
        assert base.diagnostic_product == "test_prod"

    def test_initialization_none(self):
        """
        Test BaseMixin initialization
        when lists are None.
        """
        base = BaseMixin()
        assert base.catalog == "ensemble_catalog"
        assert base.model == "ensemble_model"
        assert base.exp == "ensemble_exp"
        assert base.source == "ensemble_source"

    def test_initialization_multi(self):
        """
        Test BaseMixin initialization
        with multi-item lists.
        """
        base = BaseMixin(
            catalog_list=["cat1", "cat2"],
            model_list=["mod1", "mod2"],
            exp_list=["exp1", "exp2"],
            source_list=["src1", "src2"],
        )
        assert base.catalog == "multi_catalog"
        assert base.model == "multi_model"
        assert base.exp == "multi_exp"
        assert base.source == "multi_source"

    def test_save_netcdf(self, tmp_path):
        """
        Test that BaseMixin successfully
        hands off to OutputSaver to save a NetCDF.
        """
        # Create a dummy DataArray
        data = xr.DataArray(
            np.random.rand(10, 10),
            dims=["lat", "lon"],
            coords={"lat": np.linspace(-90, 90, 10), "lon": np.linspace(0, 360, 10)},
            name="dummy_var",
        )

        base = BaseMixin(
            diagnostic_name="ensemble",
            diagnostic_product="test_prod",
            catalog_list=["cat1"],
            model_list=["mod1", "mod2"],
            exp_list=["exp1"],
            outputdir=str(tmp_path),
        )

        # Execute save
        base.save_netcdf(
            var="dummy_var",
            data_name="mean",
            data=data,
            description="Test save netcdf",
            startdate="2000-01-01",
            enddate="2000-12-31",
        )

        # OutputSaver creates a "netcdf" subfolder in the outputdir
        nc_dir = tmp_path / "netcdf"
        assert nc_dir.exists()

        # Check if any .nc file was created
        nc_files = list(nc_dir.glob("*.nc"))
        assert len(nc_files) == 1
        assert "dummy_var" in nc_files[0].name
        assert "mean" in nc_files[0].name

        # The metadata list the models, and the source is not given
        attrs = xr.open_dataset(nc_files[0]).attrs
        assert attrs["model"] == "mod1,mod2"
        assert attrs["source"] == "ensemble_source"

    def test_save_figure(self, tmp_path):
        """
        Test that BaseMixin successfully
        hands off to OutputSaver to save a figure.
        """
        # Create a dummy figure
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [1, 4, 9])

        base = BaseMixin(
            diagnostic_name="ensemble",
            diagnostic_product="test_prod",
            catalog_list=["cat1"],
            model_list=["mod1"],
            exp_list=["exp1"],
            outputdir=str(tmp_path),
        )

        # Execute save for the main figure
        base.save_figure(var="dummy_var", fig=fig, description="Test save figure", format="png", dpi=50)

        # OutputSaver creates a "png" subfolder in the outputdir
        png_dir = tmp_path / "png"
        assert png_dir.exists()

        # Check if the .png files were created
        png_files = list(png_dir.glob("*.png"))
        assert len(png_files) >= 1

        plt.close("all")

    def test_save_figure_name_with_reference(self, tmp_path):
        """The figure is named after the diagnostic and product, with the full reference triplet."""
        fig, _ = plt.subplots()
        base = BaseMixin(
            diagnostic_name="atmosphere2d",
            diagnostic_product="timeseries",
            catalog_list=["cat1"],
            model_list=["mod1"],
            exp_list=["exp1"],
            ref_catalog="obs",
            ref_model="refmod",
            ref_exp="refexp",
            outputdir=str(tmp_path),
        )

        base.save_figure(var="2t", fig=fig, format="png", dpi=50)

        names = [path.name for path in (tmp_path / "png").glob("*.png")]
        assert names == ["atmosphere2d.timeseries.cat1.mod1.exp1.ensemble.obs.refmod.refexp.2t.png"]

        plt.close("all")

    def test_save_figure_names_the_statistic_as_a_realization(self, tmp_path):
        """A statistic takes the place of the realization; the reference is named only if the plot uses it."""
        base = BaseMixin(
            diagnostic_name="atmosphere2d",
            diagnostic_product="seasonal_bias",
            catalog_list=["cat1"],
            model_list=["mod1"],
            exp_list=["exp1"],
            ref_model="refmod",
            ref_exp="refexp",
            outputdir=str(tmp_path),
        )

        for data_name in ("ensemble_mean", "ensemble_std", "ensemble_bias_mean"):
            fig, _ = plt.subplots()
            base.save_figure(var="2t", fig=fig, data_name=data_name, format="png", dpi=50)

        names = sorted(path.name for path in (tmp_path / "png").glob("*.png"))
        assert names == [
            "atmosphere2d.seasonal_bias.cat1.mod1.exp1.ensemble.mean.2t.png",
            "atmosphere2d.seasonal_bias.cat1.mod1.exp1.ensemble.mean.refmod.refexp.2t.png",
            "atmosphere2d.seasonal_bias.cat1.mod1.exp1.ensemble.std.2t.png",
        ]

        plt.close("all")

    def test_save_figure_metadata_matches_the_members(self, tmp_path):
        """
        The dashboard pairs the figures by their metadata: the model is a plain string, the bias of the
        ensemble mean has the metadata of a member bias, and the other maps carry a "plotted" key.
        """
        base = BaseMixin(
            diagnostic_name="atmosphere2d",
            diagnostic_product="bias",
            catalog_list=["cat1"],
            model_list=["mod1"],
            exp_list=["exp1"],
            source_list=["src1"],
            ref_model="refmod",
            ref_exp="refexp",
            outputdir=str(tmp_path),
        )
        for data_name in ("ensemble_mean", "ensemble_std", "ensemble_bias_mean", None):
            fig, _ = plt.subplots()
            base.save_figure(var="2t", fig=fig, data_name=data_name, format="png", dpi=50)

        def metadata(realization, ref=""):
            name = f"atmosphere2d.bias.cat1.mod1.exp1.{realization}{ref}.2t.png"
            return Image.open(tmp_path / "png" / name).info

        bias = metadata("ensemble.mean", ".refmod.refexp")
        assert bias["model"] == "mod1"
        assert bias["exp"] == "exp1"
        assert bias["source"] == "src1"
        assert "plotted" not in bias
        assert metadata("ensemble.mean")["plotted"] == "ensemble_mean"
        assert metadata("ensemble.std")["plotted"] == "ensemble_std"
        assert "data" not in metadata("ensemble", ".refmod.refexp")

        plt.close("all")

    @pytest.mark.parametrize(
        "data_name, thinned",
        [("ensemble_mean", True), ("ensemble_std", True), ("ensemble_bias_mean", False), (None, False)],
    )
    def test_save_figure_thins_only_the_mean_and_std_colorbars(self, tmp_path, data_name, thinned):
        """The bias plots keep the ticks set by the diagnostic, even if their labels are close."""
        base = BaseMixin(catalog_list=["cat1"], model_list=["mod1"], exp_list=["exp1"], outputdir=str(tmp_path))
        ticks = np.linspace(0, 30, 61)
        fig, ax = plt.subplots()
        cbar = fig.colorbar(ax.imshow([[0, 30]]), ticks=ticks)

        base.save_figure(var="thickness", fig=fig, data_name=data_name, format="png", dpi=50)

        assert (len(cbar.get_ticks()) < len(ticks)) is thinned

        plt.close("all")

    def test_save_figure_variable_key(self, tmp_path):
        """Sea ice writes its variable as "method", as the diagnostic does, and its region in the description."""
        base = BaseMixin(
            diagnostic_name="seaice",
            diagnostic_product="bias",
            catalog_list=["cat1"],
            model_list=["mod1"],
            exp_list=["exp1"],
            region="Arctic",
            outputdir=str(tmp_path),
        )
        base.var_key = "method"
        base.climatology_product = "climatology"
        fig, _ = plt.subplots()
        base.save_figure(var="fraction", fig=fig, data_name="ensemble_mean", format="png", dpi=50)

        (path,) = (tmp_path / "png").glob("*.png")
        assert path.name == "seaice.climatology.cat1.mod1.exp1.ensemble.mean.fraction.arctic.png"
        info = Image.open(path).info
        assert info["method"] == "fraction"
        assert info["region"] == "Arctic"
        assert "var" not in info
        assert info["Description"] == (
            "Ensemble mean of the climatology of fraction in the Arctic region. Model mod1, experiment exp1."
        )

        plt.close("all")

    def test_save_figure_climatology_product(self, tmp_path):
        """The maps of the ensemble mean and standard deviation are named and described as climatologies, not as biases."""
        base = BaseMixin(
            diagnostic_name="atmosphere2d",
            diagnostic_product="bias",
            catalog_list=["cat1"],
            model_list=["mod1"],
            exp_list=["exp1"],
            ref_model="refmod",
            ref_exp="refexp",
            outputdir=str(tmp_path),
        )
        base.climatology_product = "annual_climatology"
        for data_name in ("ensemble_mean", "ensemble_std", "ensemble_bias_mean"):
            fig, _ = plt.subplots()
            base.save_figure(var="2t", fig=fig, data_name=data_name, format="png", dpi=50)

        names = sorted(path.name for path in (tmp_path / "png").glob("*.png"))
        assert names == [
            "atmosphere2d.annual_climatology.cat1.mod1.exp1.ensemble.mean.2t.png",
            "atmosphere2d.annual_climatology.cat1.mod1.exp1.ensemble.std.2t.png",
            "atmosphere2d.bias.cat1.mod1.exp1.ensemble.mean.refmod.refexp.2t.png",
        ]
        info = Image.open(tmp_path / "png" / names[0]).info
        assert info["diagnostic_product"] == "annual_climatology"
        descriptions = [Image.open(tmp_path / "png" / name).info["Description"] for name in names]
        assert descriptions == [
            "Ensemble mean of the annual climatology of 2t. Model mod1, experiment exp1.",
            "Ensemble standard deviation of the annual climatology of 2t. Model mod1, experiment exp1.",
            "atmosphere2d bias for cat1 and mod1 with exp1",
        ]

        plt.close("all")
