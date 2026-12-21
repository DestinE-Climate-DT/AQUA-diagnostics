.. _ensemble:

Ensemble diagnostics
====================

In many areas of climate research, ensemble analysis is a standard approach to assess the robustness of model results and to quantify the uncertainty linked to numerical simulations.
By combining multiple simulations, whether from different models, parameter choices, or perturbed initial conditions, ensemble methods provide more reliable estimates of the behaviour of the system being studied.

The **Ensemble** diagnostics offers a set of tools to compute and visualise basic ensemble statistics, such as the point-wise mean and standard deviation.
These metrics help users examine both the typical response of the ensemble and the variability across its members, giving an indication of model agreement and the confidence that can be placed in the simulated fields.

It supports ensemble analysis for 1D time series, latitude profiles and seasonal cycles, 2D ``LatLon`` spatial maps (annual and seasonal climatologies, sea ice), and 2D ``LevLat`` zonal sections, with the option to use weighted statistics for multi-model ensembles.

This section documents the Ensemble diagnostics available in AQUA-diagnostics.

.. toctree::
   :maxdepth: 2

   ensemble_analysis
   ensemble_timeseries
   ensemble_maps
   ensemble_profiles
   ensemble_zonal
   ensemble_seaice

Authors and contributors
------------------------

This diagnostic is authored and maintained by Maqsood Mubarak Rajput (`@maqsoodrajput <https://github.com/maqsoodrajput>`_, `maqsoodmubarak.rajput@awi.de <mailto:maqsoodmubarak.rajput@awi.de>`_).
Contributions are welcome — please open an issue or a pull request.
For questions or suggestions, contact the AQUA team or the maintainers.

Detailed API
------------

.. automodule:: aqua.diagnostics.ensemble
    :members:
    :undoc-members:
    :show-inheritance:

.. note::
   WORK IN PROGRESS
