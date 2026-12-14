Visualize the kernel space
==========================

This tutorial continues from :doc:`selection`.

Kernel principal component analysis (kPCA) projects the kernel onto the
directions along which the structures differ most, so the ensemble can be
drawn as a map on which similar structures lie close together:

.. code-block:: python

   from tastet.kpca import fit_kpca
   from tastet.plotting.kpca import plot_kpca

   result = fit_kpca(K, n_components=2)
   print(result.explained_variance)  # fraction of the variance along each axis
   plot_kpca(result, color_values=energies, color_label="Energy (eV)", save="kpca.png")

:func:`~tastet.selection.plot_selection` draws the same map with the selected
structures highlighted:

.. code-block:: python

   from tastet.selection import plot_selection

   projections = pd.DataFrame(result.projections, columns=["kpc1", "kpc2"])
   plot_selection(
       projections,
       idx_pool,
       selected_indices,
       100 * result.explained_variance,
       save_path="selection.png",
   )

The map shows only part of the variance, so two structures close on it can
still differ. The selection uses the full kernel.
