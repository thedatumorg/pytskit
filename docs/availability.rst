Model Availability
==================

pytskit covers 272 algorithms. Most of them run right after the installation. Some need an extra
package, and some need external code that we cannot ship for licensing reasons.

Optional packages
-----------------

These methods raise an ``ImportError`` until the extra package is installed:

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Methods
     - Command
   * - ``MrSQM``
     - ``pip install mrsqm`` (GPL-3.0)
   * - ``MrSEQL``
     - ``pip install mrseql``
   * - ``Catch22`` (transformation and classifier), ``catch22_i_measure``, ``FreshPRINCE``,
       ``CanonicalIntervalForest``, ``DrCIFClassifier``
     - ``pip install "pycatch22>=0.4.5,<0.6"`` (GPL-3.0, may need a C compiler)

Models that need external code
------------------------------

pytskit has the interface of the models below, but does not ship their code: either the licence of the
original code does not allow it, or we have not yet confirmed the licence. For now, using one raises
``ModelNotIncludedError``. In the API reference they are marked with **[Needs external code]**.

.. external-code-table::
