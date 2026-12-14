Measure the coverage of a selection
===================================

This tutorial continues from :doc:`selection`.

Three metrics measure how well a selection represents the ensemble it was
drawn from (Fig. 2 of the `TASTET paper
<https://doi.org/10.26434/chemrxiv.15008498/v1>`_):

- The **fill distance** is the largest distance between a structure of the
  ensemble and its nearest selected structure. Every structure has a selected
  one within this distance, so lower values mean more complete coverage.
- The **separation distance** is the smallest distance between two selected
  structures. Values near zero mean redundant picks.
- The **energy fill distance** is the largest energy difference between a
  structure of the ensemble and the selected structure closest to it in
  energy. It needs the energy of every structure, which a benchmark has, and
  so does this toy ensemble.

The first two use the kernel-induced distance of
:func:`~tastet.selection.kernel_to_distance`, from 0 for identical structures
to √2. :func:`~tastet.metrics.coverage.coverage_curve` gives the three after
each selected structure:

.. code-block:: python

   from tastet.metrics.coverage import coverage_curve
   from tastet.selection import kernel_to_distance

   D = kernel_to_distance(K)
   curve = coverage_curve(D, selected_indices, idx_pool=idx_pool, energies=energies)
   print(curve.to_dataframe())

.. code-block:: text

      n_selected  fill_distance  separation_distance  energy_fill_distance
   0           1       0.068547                  NaN             10.717826
   1           2       0.045759             0.068547              8.858356
   2           3       0.042454             0.045759              8.858356
   3           4       0.035347             0.042454              8.858356
   4           5       0.030801             0.035347              8.858356
   5           6       0.027181             0.030801              7.540705
   6           7       0.024854             0.027181              3.773027
   7           8       0.024286             0.024854              3.773027
   8           9       0.020618             0.024286              3.773027
   9          10       0.020464             0.020618              3.773027

Farthest point sampling selects one structure at a time, so its first ``n``
picks are its selection for ``n`` structures, and the table gives the metrics
for every number of structures up to 10. Each pick is the structure that set
the fill distance, so the separation distance at ``n`` equals the fill
distance at ``n - 1``. k-medoids optimizes all of its
selection for the number asked, so select for each number and measure each
selection on its own:

.. code-block:: python

   from tastet.metrics.coverage import fill_distance, separation_distance

   for k in (5, 10):
       _, pool, picks = select_structures(K, meta, k=k, method="kmedoids")
       print(k, fill_distance(D, picks, idx_pool=pool), separation_distance(D, picks))
