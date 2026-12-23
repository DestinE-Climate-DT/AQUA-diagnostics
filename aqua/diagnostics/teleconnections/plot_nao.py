import matplotlib.pyplot as plt
import xarray as xr
from cartopy.crs import NorthPolarStereo

from aqua.core.graphics import indexes_plot, plot_single_map, plot_single_map_diff
from aqua.core.logger import log_configure
from aqua.core.util import apply_circular_window, figure_size
from aqua.diagnostics.base import TitleBuilder

from .base import PlotBaseMixin, _homogeneize_maps


class PlotNAO(PlotBaseMixin):
    def __init__(
        self, indexes=None, ref_indexes=None, outputdir: str = "./", overwrite: bool = True, loglevel: str = "WARNING"
    ):
        """
        Plot the NAO products.

        Args:
            indexes (list): List of indexes to plot.
            ref_indexes (list): List of reference indexes to plot.
            outputdir (str): Directory to save the plots. Default is './'.
            overwrite (bool): If True, overwrite the plots. Default is True.
            loglevel (str): Log level for the logger. Default is 'WARNING'.
        """
        super().__init__(
            indexes=indexes,
            ref_indexes=ref_indexes,
            diagnostic="nao",
            outputdir=outputdir,
            overwrite=overwrite,
            loglevel=loglevel,
        )
        self.logger = log_configure(log_name="PlotNAO", log_level=loglevel)

    def plot_index(self, thresh: float = 0.0, labels: list = None):
        """
        Plot the NAO index.

        Args:
            thresh (float): Threshold for the index. Default is 0.0.
            labels (list): List of labels for the indexes. Default is None, in which case the labels are set automatically.

        Returns:
            fig: Figure object.
            axs: Axes object.
        """
        # Join the indexes in a single list
        indexes = self.indexes + self.ref_indexes

        labels = super().set_labels() if labels is None else labels

        title = TitleBuilder(
            diagnostic="NAO index",
            model=self.models,
            exp=self.exps,
            comparison="compared to" if self.ref_models else None,
            ref_model=self.ref_models,
            ref_exp=self.ref_exps,
        ).generate()

        fig, axs = indexes_plot(
            indexes=indexes,
            thresh=thresh,
            suptitle=title,
            ylabel="NAO index",
            labels=labels,
            loglevel=self.loglevel,
        )

        return fig, axs

    def set_index_description(self):
        """
        Build the description for the NAO index plot.
        Adds information about the months window used to compute the index.
        """
        description = super().set_index_description(index_name="NAO")
        months_window = self.indexes[0].attrs["months_window"]
        description += f" The index is computed as a {months_window}-month running mean."
        return description

    def plot_maps(
        self,
        maps=None,
        ref_maps=None,
        statistic: str = None,
        vmin: float = None,
        vmax: float = None,
        vmin_diff: float = None,
        vmax_diff: float = None,
        cmap: str = "RdBu_r",
        **kwargs,
    ):
        """
        Plot the maps for the NAO products.

        Args:
            maps (list): List of maps to plot.
            ref_maps (list): List of reference maps to plot.
            statistic (str): Statistic to plot. Default is None.
            vmin (float): Minimum value for the color value. Default is None.
            vmax (float): Maximum value for the color value. Default is None.
            vmin_diff (float): Minimum value for the color value for the difference. Default is None.
            vmax_diff (float): Maximum value for the color value for the difference. Default is None.
            cmap (str): Colormap to use for the plots. Default is 'RdBu_r'.
            **kwargs: Additional arguments for the plotting function.

        Returns:
            fig: Figure object.
        """
        map_to_check = maps if isinstance(maps, xr.DataArray) else maps[0]

        # This var is used by _homogeneize_maps to eventually convert units.
        # The label for title and colorbar is set by _homogeneize_maps, which returns var_label.
        var = map_to_check.shortName if hasattr(map_to_check, "shortName") else map_to_check.long_name
        self.logger.debug(f"Plotting {var} maps")

        if statistic == "correlation":
            vmin = -1.0
            vmax = 1.0
            vmin_diff = -0.5
            vmax_diff = 0.5
        elif statistic == "regression" and vmin is None and vmax is None:
            vmin = -4.0
            vmax = 4.0
            vmin_diff = -5.0
            vmax_diff = 5.0

        maps, ref_maps, var_label = _homogeneize_maps(maps=maps, ref_maps=ref_maps, var=var)

        # Plot details
        proj = NorthPolarStereo(central_longitude=-20.0)
        extent = [-180, 180, 10, 90]

        # The round polar map is limited by the height: 1.1 lets it fill the figure width
        fig = plt.figure(figsize=figure_size(1.1), layout="compressed")
        ax = fig.add_subplot(111, projection=proj)

        ax = apply_circular_window(ax, extent=extent)

        # Case 1: no reference maps
        if maps is not None and ref_maps is None:
            # Case 1a: single map
            if isinstance(maps, xr.DataArray):
                title = self.set_map_title(
                    telecname="NAO",
                    statistic=statistic,
                    var=var_label,
                    model=maps.AQUA_model,
                    exp=maps.AQUA_exp,
                    season=getattr(maps, "AQUA_season", None),
                )

                fig, ax = plot_single_map(
                    data=maps,
                    fig=fig,
                    ax=ax,
                    vmin=vmin,
                    vmax=vmax,
                    cmap=cmap,
                    cbar_label=var_label,
                    title=title,
                    return_fig=True,
                    loglevel=self.loglevel,
                    **kwargs,
                )

            # Case 1b: multiple maps
            elif isinstance(maps, list):
                self.logger.warning("Multiple maps are not implemented yet.")

        # # Case 2: reference maps (maps and ref_maps are not None)
        if ref_maps is not None:
            # Case 2a: both maps and ref_maps are only one (we consider only both lists of one or both xarrays)
            if isinstance(maps, xr.DataArray) and isinstance(ref_maps, xr.DataArray):
                title = self.set_map_title(
                    telecname="NAO",
                    statistic=statistic,
                    var=var_label,
                    model=maps.AQUA_model,
                    exp=maps.AQUA_exp,
                    season=getattr(maps, "AQUA_season", None),
                    ref_model=ref_maps.AQUA_model,
                    ref_exp=ref_maps.AQUA_exp,
                )
                fig, _ = plot_single_map_diff(
                    data=maps,
                    data_ref=ref_maps,
                    fig=fig,
                    ax=ax,
                    vmin_contour=vmin if vmin is not None else None,
                    vmax_contour=vmax if vmax is not None else None,
                    vmin_fill=vmin_diff if vmin_diff is not None else None,
                    vmax_fill=vmax_diff if vmax_diff is not None else None,
                    sym=True if vmax_diff is None and vmin_diff is None else False,
                    sym_contour=True if vmax is None and vmin is None else False,
                    cmap=cmap,
                    cbar_label=var_label,
                    title=title,
                    return_fig=True,
                    loglevel=self.loglevel,
                    **kwargs,
                )

            # Case 2b: maps are list and ref_maps is only one
            if isinstance(maps, list) and isinstance(ref_maps, xr.DataArray):
                self.logger.error("maps is a list and ref_maps is a single map. This case is not implemented yet.")
                return None

            # Case 2c: maps is only one and ref_maps is list
            if isinstance(maps, xr.DataArray) and isinstance(ref_maps, list):
                self.logger.error("maps is a single map and ref_maps is a list. This case is not implemented yet.")
                return None

            # Case 2d: maps and ref_maps are lists
            if isinstance(maps, list) and isinstance(ref_maps, list):
                self.logger.error("Both maps and ref_maps are lists. This case is not implemented yet.")
                return None

        return fig

    def set_map_description(self, maps=None, ref_maps=None, statistic: str = None):
        """
        Set the description for the maps.

        Args:
            maps (list): List of maps to plot.
            ref_maps (list): List of reference maps to plot.
            statistic (str): Statistic to plot. Default is None.

        Returns:
            str: Description of the maps.
        """
        return super().set_map_description(maps=maps, ref_maps=ref_maps, statistic=statistic, telecname="NAO")
