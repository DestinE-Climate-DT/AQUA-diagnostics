.. _new_diagnostics:

Creating Custom Diagnostics
---------------------------

AQUA allows users to create custom diagnostics to suit their specific needs.
Custom diagnostics can be implemented as Python functions or classes and integrated into AQUA's diagnostic framework.

In this section we provide some guidelines for the development of new diagnostics within AQUA-diagnostics.
To develop a diagnostic outside this package, see :ref:`aqua-friends`.

.. toctree::
   :maxdepth: 1

   guidelines/class_structure
   guidelines/output_management
   guidelines/core_functions

.. _aqua-friends:

AQUA-friends
^^^^^^^^^^^^

The guidelines above apply to the diagnostics of AQUA-diagnostics, which are reviewed, tested in the continuous
integration, released with the package and maintained by the AQUA team.
A diagnostic that does not fit these requirements can be developed as an **AQUA-friend** instead: for example when it is
experimental or tied to a specific project, follows a workflow different from the AQUA-diagnostics structure,
or needs dependencies that AQUA-diagnostics does not include.

An AQUA-friend is a package in its own repository, built on top of AQUA.
Its only requirements are to depend on AQUA and to read the data through the AQUA ``Reader``:
its authors choose the dependencies, the environment, the AQUA version to pin and the release cycle, and maintain it.
AQUA-friends are not supported by the AQUA team and may break with future AQUA versions:
questions and issues about one of them belong to its own repository.
They are collected in the `AQUA-friends <https://github.com/AQUA-friends>`_ GitHub organisation.

To start a new one, use the `AQUA-friends-template <https://github.com/AQUA-friends/AQUA-friends-template>`_ repository.
Its ``README.md`` describes the environment options and the levels of coherence with AQUA, from the ``Reader`` alone
to the full AQUA-diagnostics standards: for the levels that use the AQUA-diagnostics classes, command line interface
and configuration files, the guidelines of this section apply.

If an AQUA-friend proves broadly useful, the AQUA team may work with its authors to integrate parts of it
into AQUA-diagnostics.
