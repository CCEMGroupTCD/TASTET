Tutorials
=========

These tutorials show the tools of TASTET one at a time on a toy ensemble:
200 copies of a 13-atom copper cluster with randomly displaced atoms, with
energies from the EMT potential of ASE. The ensemble builds in seconds and is
not meant to be realistic. The :doc:`../use-cases/index` apply the same tools
to real systems, in complete pipelines.

Every tutorial starts from this ensemble:

.. code-block:: python

   import numpy as np
   from ase.calculators.emt import EMT
   from ase.cluster import Icosahedron

   rng = np.random.default_rng(0)
   atoms_list, energies = [], []
   for _ in range(200):
       atoms = Icosahedron("Cu", noshells=2)  # 13 atoms
       atoms.rattle(stdev=rng.uniform(0.05, 0.25), rng=rng)
       atoms.calc = EMT()
       energies.append(atoms.get_potential_energy())
       atoms_list.append(atoms)
   energies = np.array(energies) - min(energies)  # eV, from the lowest

.. toctree::
   :maxdepth: 1

   database
   selection
   kpca
   grid_search
   coverage
