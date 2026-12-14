Tune the representation
=======================

The SOAP descriptors and the kernel have hyperparameters, such as the cutoff
radius ``r_cut``. When a property of the structures is known, such as their
energy, :func:`~tastet.sweep.run_sweep` scores every combination by centered
kernel alignment (CKA): how closely the similarities of the kernel follow
those of the property, from 0 (unrelated) to 1.

.. code-block:: python

   from tastet.metrics.cka import CKAScorer
   from tastet.sweep import run_sweep

   results = run_sweep(
       atoms_list,
       energies,
       soap_grid={"r_cut": [3.0, 4.0, 5.0], "n_max": [4, 6]},
       kernel_grid=[
           {"method": "average", "metric": "linear"},
           {"method": "average", "metric": "rbf", "gamma": "median"},
       ],
       scorer=CKAScorer(),
       fixed_soap_kw={"species": ["Cu"], "l_max": 4},
   )
   print(results.sort_values("cka", ascending=False).head())

Each row is one combination, with its score in the ``cka`` column. Build the
kernel with the best one and select as in :doc:`selection`.

In practice the property is known for a few structures only, such as those
already computed with DFT: run the sweep on those. Without any property, the
:doc:`../use-cases/index` compare the distributions of kernel-induced
distances of each combination instead.
