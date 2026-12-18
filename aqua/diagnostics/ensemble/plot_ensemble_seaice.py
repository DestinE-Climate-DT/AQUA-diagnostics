"""Bias of the sea ice ensemble mean, drawn as the bias of a member by the sea ice diagnostic."""

from aqua.diagnostics.seaice.plot_2d_seaice import Plot2DSeaIce


class PlotEnsembleSeaIce(Plot2DSeaIce):
    """
    Plot the bias of the sea ice ensemble mean with the figure of the sea ice diagnostic (reference, ensemble mean
    and their difference for each month), and save it with the names and metadata of the ensemble.

    Args:
        saver (BaseMixin): Ensemble plot class that names and saves the figure (e.g. a ``PlotEnsembleMaps``
            with ``var_key="method"`` and the long name of the region).
        **kwargs: Arguments of ``Plot2DSeaIce`` (``ref``, ``models``, ``regions_to_plot``, ``outputdir``, ``dpi``,
            ``loglevel``). ``models`` is the ensemble mean, with ``AQUA_model``, ``AQUA_exp`` and ``AQUA_region``
            attributes for the titles.
    """

    def __init__(self, saver, **kwargs):
        super().__init__(**kwargs)
        self.saver = saver

    def _save_plots(self, fig, data, diagnostic_product, description, data_ref=None, extra_keys=None):
        """Save the figure as the bias of the ensemble mean, instead of the names of a member."""
        self.saver.save_figure(
            var=self.method,
            fig=fig,
            data_name="ensemble_bias_mean",
            description=description,
            format=self.save_format,
            dpi=self.dpi,
        )
