Select structures
=================

Selection works on a similarity kernel between the structures. Compute the
SOAP descriptors of every structure and build the kernel from them:

.. code-block:: python

   from tastet.kernel import compute_kernel
   from tastet.soap_utils import compute_soap

   soap_list = compute_soap(atoms_list, species=["Cu"], r_cut=4.0, n_max=6, l_max=4)
   K = compute_kernel(soap_list, method="average", metric="linear")

``K[i, j]`` is 1 for identical structures and decreases as structures ``i``
and ``j`` differ.

:func:`~tastet.selection.select_structures` picks *k* structures spread over
the kernel space. It takes a table with one row per structure, in the order of
the kernel rows:

.. code-block:: python

   import pandas as pd

   from tastet.selection import select_structures

   meta = pd.DataFrame({"configuration_id": range(1, 201), "E": energies})
   selected, idx_pool, selected_indices = select_structures(
       K, meta, k=10, method="fps"
   )

*selected* holds the rows of *meta* of the selected structures,
*selected_indices* their kernel rows, and *idx_pool* the kernel rows of the
candidates. Farthest point sampling (``method="fps"``) adds, one at a time,
the structure farthest from those already selected. k-medoids
(``method="kmedoids"``) splits the ensemble into *k* clusters and takes the
most central structure of each.

To select only among the structures up to an energy, filter the candidates
first (``energy_max`` is in the unit of the ``E`` column):

.. code-block:: python

   low_selected, low_pool, low_indices = select_structures(
       K, meta, k=10, method="fps", energy_max=2.0, energy_col="E"
   )

:func:`~tastet.selection.select_additional` extends a selection: it
continues farthest point sampling from the structures already selected, for
example after their DFT calculations:

.. code-block:: python

   from tastet.selection import select_additional

   _, _, new_indices = select_additional(
       K, meta, preselected_indices=selected_indices, k=5
   )
