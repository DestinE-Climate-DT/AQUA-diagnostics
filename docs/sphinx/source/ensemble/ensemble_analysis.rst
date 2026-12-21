.. _ensemble_analysis:

Ensemble analysis
=================

Description
-----------

``aqua analysis ensemble`` computes the ensemble statistics of an experiment from the output that ``aqua analysis`` already produced for each realization.
It does not read the model data again, so the analysis of the single realizations has to be completed first.

.. code-block:: bash

    aqua analysis ensemble --catalog <catalog> --model <model> --exp <exp> --source <source> -o <outputdir>

The realizations are read from ``<outputdir>/<catalog>/<model>/<exp>/r<N>/`` and the results are written to ``<outputdir>/<catalog>/<model>/<exp>/ensemble/``, with the same layout as a realization: one folder per collection (e.g. ``ensemble/atmosphere2d/``) and files named after the collection and the product of the diagnostic, with ``ensemble`` as realization (e.g. ``atmosphere2d.timeseries.<catalog>.<model>.<exp>.ensemble.obs.BERKELEY-EARTH.aqua-filled.2t.png``).
The figures of a statistic have it after ``ensemble``, in place of the realization, so that they sort next to the figures of the members:
``atmosphere2d.seasonal_bias.<catalog>.<model>.<exp>.ensemble.mean.BERKELEY-EARTH.aqua-filled.2t.png`` is the bias of the ensemble mean,
to compare with ``…r2.BERKELEY-EARTH.aqua-filled.2t.png``. The maps of the ensemble mean and standard deviation are climatologies, not biases:
they are named ``annual_climatology``, ``seasonal_climatology``, ``vertical_climatology`` (zonal means) or ``climatology`` (sea ice),
e.g. ``atmosphere2d.seasonal_climatology.<catalog>.<model>.<exp>.ensemble.mean.2t.png`` and ``…ensemble.std.2t.png``.
The NetCDF files of the statistics have the same products and end with ``ensemble_mean`` and ``ensemble_std``.
The metadata of the figures follow the realizations as well, so that the AQUA dashboard pairs the bias of the ensemble mean with the bias of each member;
the maps of the ensemble mean and standard deviation carry a ``plotted`` key (``ensemble_mean``, ``ensemble_std``).
The list of realizations is taken from the catalog.
The ``experiment.yaml`` of the first realization that has it is copied to ``ensemble/``, with ``realization: ensemble``,
so that the dashboard shows the same title and description as for the members.

Collections
-----------

The collections are set in ``config.aqua-analysis-ensemble.yaml``. Each of them reads the same configuration files of ``config/collections/jinja`` as ``aqua analysis``, rendered with the same ``--kind``, so that the ensemble finds the outputs and the references of the realizations (the ``default`` rendering is in ``config/collections/legacy``):

.. list-table::
   :header-rows: 1

   * - Collection
     - Configuration file
     - Products
   * - ``atmosphere2d``
     - ``config-atmosphere2d-temperature.j2``
     - Time series, annual and seasonal maps, seasonal cycles, latitude profiles
   * - ``atmosphere3d``
     - ``config-atmosphere3d-plev.j2``
     - Zonal means
   * - ``ocean2d``
     - ``config-ocean2d-sst.j2``
     - Time series, annual and seasonal maps, seasonal cycles, latitude profiles
   * - ``water_cycle``
     - ``config-water_cycle-precipitation.j2``
     - Time series, annual and seasonal maps, seasonal cycles, latitude profiles
   * - ``seaice``
     - ``config-seaice-concentration.j2`` and ``config-seaice-thickness.j2``
     - Sea ice maps

The blocks that the ensemble does not support (e.g. ``histogram``) are ignored.
Time series and seasonal cycles are computed for the ``global`` region and for the regions of the block, as the diagnostics write them.

Ensemble plot settings
----------------------

The graphical settings of the ensemble products go in an ``ensemble_plot`` block of the diagnostic block, so that the configuration files are shared with the diagnostics.
It has the same layout as ``plot_params`` (``default`` settings, overridden by the ones of a variable, method or region) and overrides it; the bias plots use the ``plot_params`` of the diagnostic:

.. code-block:: yaml

    biases:
      run: true
      diagnostic_name: 'atmosphere2d'
      variables: ['2t']
      plot_params:          # used by the diagnostic and by the ensemble bias
        2t:
          vmin: -7
          vmax: 7
      ensemble_plot:        # used by the ensemble only
        2t:
          vmin_ensemble: 250       # ensemble mean
          vmax_ensemble: 310
          vmin_std_ensemble: 0     # ensemble STD
          vmax_std_ensemble: 2

The available keys are described in the page of each product.

Products
--------

Each block of the ``diagnostics`` section of a configuration file enables one product when it contains ``run: true``:

.. list-table::
   :header-rows: 1

   * - Block
     - Realization output
     - Product
   * - ``timeseries``
     - ``timeseries``
     - :ref:`ensemble_timeseries`
   * - ``biases``
     - ``annual_climatology`` and, with ``seasons: true``, ``seasonal_climatology``
     - :ref:`ensemble_maps`, or :ref:`ensemble_zonal` with ``vertical: true``
   * - ``seasonalcycles``
     - ``seasonalcycles``
     - :ref:`ensemble_profiles`
   * - ``lat_lon_profiles``
     - ``zonal_profile``
     - :ref:`ensemble_profiles`
   * - ``zonal``
     - ``annual_climatology`` of 3D variables
     - :ref:`ensemble_zonal`
   * - ``seaice_2d_bias``
     - ``bias`` of the sea ice diagnostic
     - :ref:`ensemble_seaice`

Missing realizations
--------------------

If the file of a realization is missing, a warning lists the realizations involved and the statistics are computed from the remaining ones.
Seasonal maps, seasonal cycles, latitude profiles, zonal means and sea ice maps are skipped if less than two realizations are available.
Time series and annual maps do not have this check yet: with a single realization the annual maps are produced anyway,
and the time series stop the collection with an error.
Check the logs of each collection: a warning does not make the analysis fail, and the statistics of a variable may then use fewer members than those of the others.

Reference data is read from the output of the realizations too, from the first folder that contains it.
If it is not available, only the ensemble products are plotted.

Publishing to the dashboard
---------------------------

The ensemble is published as one more realization of the experiment, after the realizations themselves:

.. code-block:: bash

    aqua push <outputdir> <catalog>/<model>/<exp>/ensemble

It appears on the dashboard next to the realizations, and each figure is aligned with the same figure of the members.
The maps of the ensemble mean and standard deviation (``annual_climatology``, ``seasonal_climatology``, ``vertical_climatology``
and the sea ice ``climatology``) have no counterpart in the realizations: the ``exclude`` list of ``config.grouping.yaml``
leaves them out of the push, while they remain in the output folder.

Authors and contributors
------------------------

This diagnostic is authored and maintained by Maqsood Mubarak Rajput (`@maqsoodrajput <https://github.com/maqsoodrajput>`_, `maqsoodmubarak.rajput@awi.de <mailto:maqsoodmubarak.rajput@awi.de>`_).
Contributions are welcome — please open an issue or a pull request.
For questions or suggestions, contact the AQUA team or the maintainers.
